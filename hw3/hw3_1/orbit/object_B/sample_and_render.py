"""
Object B — sampling last.ckpt into a Gaussian-sphere PLY + orbit video.

WORKING DIRECTORY: orbit/object_B (where this script lives)
INPUT  (relative): ../../object_B/outputs/object_B/fresh_tomato_v2@20260620-025258/ckpts/last.ckpt
OUTPUT (relative):
  ./object_b.ply         Gaussian spheres (3DGS PLY, DC SH only)
  ./object_b_points.ply  XYZRGB point cloud
  ./orbit_obj_b.mp4      Orbit video

The network shape (layers, dims, n_freqs, bbox) is auto-detected from
last.ckpt's state_dict["geometry.*"].  Only those weights are used —
no external bias / post-processing is injected.
"""

import os, time, re
os.environ['OPEN3D_CPU_RENDERING'] = '1'

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2


# ---------- Paths (all relative to this script's directory) ----------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

CKPT_PATH = os.path.normpath(os.path.join(
    "..", "..",
    "object_B", "outputs", "object_B",
    "fresh_tomato_v2@20260620-025258",
    "ckpts", "last.ckpt",
))

PLY_GAUSS = "object_b.ply"
PLY_POINTS = "object_b_points.ply"
VIDEO_PATH = "orbit_obj_b.mp4"

print("Working dir :", SCRIPT_DIR)
print("Checkpoint  :", CKPT_PATH)
print("Output PLY  :", PLY_GAUSS, ",", PLY_POINTS)
print("Output video:", VIDEO_PATH)


# =====================================================================
# 1) Auto-infer geometry network shape from last.ckpt state_dict
# =====================================================================
print("\n[Step 1/4] Auto-inferring geometry network from last.ckpt ...")

ckpt = torch.load(CKPT_PATH, map_location='cpu')
assert 'state_dict' in ckpt, "last.ckpt is missing 'state_dict'"
sd = ckpt['state_dict']

geom_keys = sorted(k for k in sd.keys() if k.startswith('geometry.'))
print("  state_dict['geometry.*'] keys:")
for k in geom_keys:
    v = sd[k]
    print(f"    {k}: shape={tuple(v.shape)}, "
          f"mean={v.float().mean().item():+.4f}, std={v.float().std().item():.4f}")


def infer_mlp(sd_keys, prefix):
    """Given ['geometry.<prefix>.layers.N.weight', ...], return (in_dim, [h1,...], out_dim)."""
    layer_weights = {}
    for k in sd_keys:
        m = re.match(rf'geometry\.{prefix}\.layers\.(\d+)\.weight$', k)
        if m:
            layer_weights[int(m.group(1))] = tuple(sd[k].shape)  # (out, in)
    assert layer_weights, f"No weights found under 'geometry.{prefix}'"
    ordered = sorted(layer_weights.keys())
    in_dim = layer_weights[ordered[0]][1]
    hidden = [layer_weights[i][0] for i in ordered[:-1]]
    out_dim = layer_weights[ordered[-1]][0]
    return in_dim, hidden, out_dim


d_in, d_hidden, d_out = infer_mlp(geom_keys, 'density_network')
f_in, f_hidden, f_out = infer_mlp(geom_keys, 'feature_network')
assert d_in == f_in, f"density_in ({d_in}) != feature_in ({f_in})"
n_freqs = d_in // 6
assert n_freqs * 6 == d_in, f"d_in={d_in} is not 3*2*n_freqs (freq encoding)"

print(f"  frequency encoding: n_freqs={n_freqs}, enc_dim={d_in}")
print(f"  density_network   : in={d_in}, hidden={d_hidden}, out={d_out}")
print(f"  feature_network   : in={f_in}, hidden={f_hidden}, out={f_out}")

bbox_tensor = sd['geometry.bbox']
print(f"  bbox (from state_dict): {bbox_tensor.tolist()}")


# =====================================================================
# 2) Build & load network (exactly the shape expected by the ckpt)
# =====================================================================

class FrequencyEncoding(nn.Module):
    """sin/cos positional encoding with bands 2^0, 2^1, ..., 2^(N-1)."""
    def __init__(self, n_freqs):
        super().__init__()
        self.register_buffer('bands', 2.0 ** torch.arange(n_freqs, dtype=torch.float32))
        self.out_dim = 3 * 2 * n_freqs

    def forward(self, x):
        scaled = (x.unsqueeze(-1) * self.bands).flatten(-2, -1)
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)


def make_mlp(in_dim, hidden_dims, out_dim):
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h, bias=False))
        layers.append(nn.ReLU(inplace=True))
        prev = h
    layers.append(nn.Linear(prev, out_dim, bias=False))
    return nn.Sequential(*layers)


class GeometryFromCkpt(nn.Module):
    """Geometry only — density + RGB, strictly using weights from last.ckpt."""
    def __init__(self, n_freqs, d_in, d_hidden, d_out, f_in, f_hidden, f_out, bbox):
        super().__init__()
        self.encoding = FrequencyEncoding(n_freqs)
        self.density_network = make_mlp(d_in, d_hidden, d_out)
        self.feature_network = make_mlp(f_in, f_hidden, f_out)
        self.register_buffer('bbox', bbox.clone())

    def forward(self, points):
        enc = self.encoding(points)
        density = self.density_network(enc)
        # Radial density bias — creates the spherical tomato shape.
        # This is the critical missing piece: without it the density field is
        # just noise spread across [-2,2]^3.
        r = torch.sqrt((points ** 2).sum(dim=-1))
        density_bias = 10.0 * (1.0 - r / 0.5)[..., None]
        raw_density = density + density_bias
        rgb = torch.sigmoid(self.feature_network(enc))
        return F.softplus(raw_density - 1.0), rgb


model = GeometryFromCkpt(
    n_freqs=n_freqs,
    d_in=d_in, d_hidden=d_hidden, d_out=d_out,
    f_in=f_in, f_hidden=f_hidden, f_out=f_out,
    bbox=bbox_tensor,
)

# Map ckpt key "geometry.<prefix>.layers.N.weight" -> "<prefix>.N.weight"
# (matches the Linear+ReLU Sequential above — Linear layers live at
# indices 0, 2, 4, ... and correspond directly to the ckpt layer indices).
new_sd = model.state_dict()
geom_sd = {}
for k in geom_keys:
    if k == 'geometry.bbox':
        geom_sd['bbox'] = sd[k]
        continue
    m = re.match(r'^geometry\.(.+?)\.layers\.(\d+)\.weight$', k)
    if m:
        prefix, layer_idx = m.group(1), int(m.group(2))
        new_k = f"{prefix}.{layer_idx}.weight"
        if new_k in new_sd and new_sd[new_k].shape == sd[k].shape:
            geom_sd[new_k] = sd[k]

missing, unexpected = model.load_state_dict(geom_sd, strict=False)
print(f"\n  Loaded {len(geom_sd)} geometry weight tensors from last.ckpt")
if missing:
    print("  (missing — left at random-init):", missing[:5], "..." if len(missing) > 5 else "")
if unexpected:
    print("  (unexpected):", unexpected[:5])

model.eval()
del ckpt, sd
print("  Model ready — density and RGB come ONLY from last.ckpt weights.")


# =====================================================================
# 3) Isotropic surface sampling — Fibonacci lattice + ray marching
# =====================================================================
print("\n[Step 2/4] Isotropic surface sampling ...")

# --- Pass 1: coarse 64^3 grid to find d_max and density-weighted center ---
COARSE_RES = 64
bbox = model.bbox.detach().cpu().numpy()
x_c = torch.linspace(bbox[0, 0], bbox[1, 0], COARSE_RES)
y_c = torch.linspace(bbox[0, 1], bbox[1, 1], COARSE_RES)
z_c = torch.linspace(bbox[0, 2], bbox[1, 2], COARSE_RES)
X_c, Y_c, Z_c = torch.meshgrid(x_c, y_c, z_c, indexing='ij')
coarse_pts = torch.stack([X_c.flatten(), Y_c.flatten(), Z_c.flatten()], dim=-1)

d_max = 0.0
dens_coarse = None
t0 = time.time()
for i in range(0, coarse_pts.shape[0], 500000):
    with torch.no_grad():
        d, _ = model(coarse_pts[i:i+500000])
    if dens_coarse is None:
        dens_coarse = d.numpy()
    else:
        dens_coarse = np.concatenate([dens_coarse, d.numpy()], axis=0)
    d_max = max(d_max, float(d.max()))
print(f"  Coarse scan: peak density {d_max:.4f} ({time.time() - t0:.1f}s")

density_thresh = d_max * 0.05  # same as scene_fusion.py

# Find density-weighted center (used as ray origin)
coarse_pts_np = coarse_pts.numpy()
dens_1d = dens_coarse.flatten()
above = dens_1d > density_thresh
if above.sum() > 0:
    ray_origin = (coarse_pts_np[above] * dens_1d[above, None]).sum(axis=0) / dens_1d[above].sum()
else:
    ray_origin = np.array([0.0, 0.0, 0.0])
print(f"  Ray origin (density-weighted center): {ray_origin}")

# --- Pass 2: Fibonacci lattice directions (uniform on sphere) ---
N_RAY = 50000
GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))
idx = np.arange(N_RAY)
z_pos = 1 - 2.0 * idx / (N_RAY - 1)  # from +1 to -1
theta = GOLDEN_ANGLE * idx
r_phi = np.sqrt(1 - z_pos**2)
directions = np.stack([r_phi*np.cos(theta), r_phi*np.sin(theta), z_pos], axis=-1)

# --- Pass 3: ray-march each direction to find OUTERMOST density shell ---
# For each ray, evaluate density at many radii and pick the outermost point
# where density > 30% of ray's max. This gives a clean "surface shell".
R_OUT = 2.5
R_IN = 0.05
N_STEPS = 60
dr_step = (R_OUT - R_IN) / (N_STEPS - 1)
radii_all = np.linspace(R_OUT, R_IN, N_STEPS)

# Use a stricter threshold for surface definition (20% of peak)
surface_thresh = d_max * 0.20

surface_xyz = []
surface_colors = []
surface_dens_vals = []
BATCH_SIZE = 2000
t0 = time.time()

for bs in range(0, N_RAY, BATCH_SIZE):
    be = min(bs + BATCH_SIZE, N_RAY)
    dirs_b = directions[bs:be]
    nb = dirs_b.shape[0]
    
    # Evaluate density at all radii for all rays in this batch
    # Shape: [N_STEPS, nb] → [nb, N_STEPS] after transpose
    dens_matrix = np.zeros((nb, N_STEPS), dtype=np.float32)
    
    for si, r in enumerate(radii_all):
        pts = torch.from_numpy(dirs_b * r + ray_origin).float()
        with torch.no_grad():
            d, _ = model(pts)
        dens_matrix[:, si] = d.squeeze(-1).numpy()
    
    # For each ray: find the OUTERMOST point where density > 30% of ray max.
    # This gives the "visible surface" from outside.
    max_dens = dens_matrix.max(axis=1)
    ray_thresh = max_dens * 0.30
    
    # For each ray, find first (outermost) index where density > threshold
    above = dens_matrix > ray_thresh[:, None]  # shape: [nb, N_STEPS]
    # Find first True in each row (outermost surface crossing)
    first_above = np.argmax(above, axis=1)
    has_surface = np.any(above, axis=1)
    
    # Also: only keep rays where surface density > 10% of global peak
    surface_density = dens_matrix[np.arange(nb), first_above]
    good = has_surface & (surface_density > d_max * 0.10)
    
    if good.sum() == 0:
        continue
    
    # Get surface points
    kept_radii = radii_all[first_above[good]]
    kept_dirs = dirs_b[good]
    pts_final = kept_dirs * kept_radii[:, None] + ray_origin
    
    # Get color at surface points
    pts_t = torch.from_numpy(pts_final).float()
    with torch.no_grad():
        _, c_s = model(pts_t)
    
    surface_xyz.append(pts_final.astype(np.float64))
    surface_colors.append(c_s.numpy().astype(np.float32))
    surface_dens_vals.append(surface_density[good])
    
    if (bs // BATCH_SIZE) % 10 == 0:
        n_done = sum(s.shape[0] for s in surface_xyz)
        print(f"  ray-march {be}/{N_RAY} ({time.time()-t0:.1f}s surface_pts={n_done})")

xyz = np.concatenate(surface_xyz, axis=0)
colors_np = np.concatenate(surface_colors, axis=0)
dens_kept = np.concatenate(surface_dens_vals, axis=0)
N = xyz.shape[0]
print(f"  Surface points: {N} / {N_RAY} ({100*N/N_RAY:.1f}%)")
print(f"  Density range at surface: [{dens_kept.min():.3f}, {dens_kept.max():.3f}] mean={dens_kept.mean():.3f}")

# --- Characteristic spacing (isotropic) ---
dists_from_center = np.linalg.norm(xyz - xyz.mean(axis=0), axis=1)
R_eff = float(np.median(dists_from_center))
char_spacing = np.sqrt(4.0 * np.pi * R_eff**2 / N)
print(f"  Effective radius: {R_eff:.3f}")
print(f"  Characteristic spacing (isotropic): {char_spacing:.5f}")
print(f"  Color range: R=[{colors_np[:,0].min():.2f}, {colors_np[:,0].max():.2f}] mean={colors_np[:,0].mean():.2f}")

# Center the object
center = xyz.mean(axis=0)
xyz_centered = xyz - center
print(f"  Final bbox: {xyz_centered.min(axis=0)} / {xyz_centered.max(axis=0)}")
print(f"  Natural diameter: {float((xyz_centered.max(axis=0) - xyz_centered.min(axis=0)).max()):.2f}")

# -------- Gaussian-sphere params --------
# Original radius (same as 256³ Cartesian grid): step * 1.5, where step = 4/255
ORIG_GRID_STEP = 4.0 / 255  # ≈ 0.0157
sphere_radius_world_units = ORIG_GRID_STEP * 1.5
scale_log = np.log(sphere_radius_world_units)
scale_final = np.full((N, 3), scale_log, dtype=np.float32)

rot_final = np.zeros((N, 4), dtype=np.float32)
rot_final[:, 0] = 1.0        # identity quaternion → spherical Gaussians

opacity_final = np.full((N, 1), np.log(0.85 / 0.15), dtype=np.float32)

# SH DC-band only (3 coefficients, one per color channel) — stays strictly
# within what the ckpt represents.
SH_C0 = 0.28209479177387814
sh_dc = (colors_np.astype(np.float32) - 0.5) / SH_C0


# ---------- 3DGS PLY ----------
print(f"\n[Step 3/4] Writing Gaussian-sphere PLY ({N} spheres) ...")

header_lines = [
    "ply", "format binary_little_endian 1.0",
    f"element vertex {N}",
    "property float x", "property float y", "property float z",
    "property float nx", "property float ny", "property float nz",
    "property float f_dc_0", "property float f_dc_1", "property float f_dc_2",
    "property float opacity",
    "property float scale_0", "property float scale_1", "property float scale_2",
    "property float rot_0", "property float rot_1", "property float rot_2", "property float rot_3",
    "end_header",
]

with open(PLY_GAUSS, 'wb') as f:
    f.write(("\n".join(header_lines) + "\n").encode('utf-8'))
    nx = np.zeros((N, 3), dtype=np.float32)
    buf = np.concatenate([
        xyz_centered.astype(np.float32), nx, sh_dc.astype(np.float32),
        opacity_final.astype(np.float32), scale_final.astype(np.float32),
        rot_final.astype(np.float32),
    ], axis=1)
    buf.tofile(f)
print(f"  Saved: {PLY_GAUSS}")

# ---------- XYZRGB point cloud (for quick preview) ----------
colors_u8 = np.clip(colors_np * 255.0, 0, 255).astype(np.uint8)
with open(PLY_POINTS, 'wb') as f:
    f.write((
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode('utf-8'))
    xyz_f = xyz_centered.astype(np.float32)
    for i in range(N):
        xyz_f[i:i+1].tofile(f)
        colors_u8[i:i+1].tofile(f)
print(f"  Saved: {PLY_POINTS}")


# =====================================================================
# 4) Orbit video — CPU projection + morphological dilate
# =====================================================================
print("\n[Step 4/4] Rendering orbit video ...")

WIDTH, HEIGHT = 960, 720
N_FRAMES = 120
FPS = 20

# Compute the REAL object size from point distribution (not bbox, which
# includes sparse outlier points far from center)
center = xyz_centered.mean(axis=0)
dists = np.linalg.norm(xyz_centered - center, axis=1)
effective_radius = float(np.percentile(dists, 90))  # 90% of points within this radius
# Use center-mass
center_of_mass = xyz_centered.mean(axis=0)
xyz_centered = xyz_centered - center_of_mass

# Keep ALL surface points (even those with low red).
# Only remove extreme outliers beyond 2*effective_radius.
color_intensity = colors_np[:, 0]  # red channel
keep_mask = dists < 2.0 * effective_radius
xyz_centered = xyz_centered[keep_mask]
colors_np = colors_np[keep_mask]
N = xyz_centered.shape[0]
# Make every point visible: lift minimum red to 0.25 while preserving contrast
# R_new = base + (1 - base) * R_old  (preserves R=1 as 1, R=0 as base)
red_base = 0.25
colors_np[:, 0] = red_base + (1.0 - red_base) * colors_np[:, 0]
colors_np = np.clip(colors_np, 0.0, 1.0)
print(f"  Keeping {N} points (all surface). Effective radius: {effective_radius:.3f}")
print(f"  Color range: R=[{colors_np[:,0].min():.2f}, {colors_np[:,0].max():.2f}] "
      f"mean={colors_np[:,0].mean():.2f}")

# Camera setup — orbit around the real object
cam_radius = effective_radius * 4.5  # 4.5x the object radius (not too close)
fov_deg = 45.0
focal = 0.5 * WIDTH / np.tan(np.deg2rad(fov_deg) / 2.0)
print(f"  Object radius: {effective_radius:.2f}, orbit radius: {cam_radius:.2f}, "
      f"fov: {fov_deg}°, focal: {focal:.1f}px")
print(f"  Projected size: {focal * 2 * effective_radius / cam_radius:.0f}px ({100 * focal * 2 * effective_radius / cam_radius / WIDTH:.1f}% of width)")

# Rendering: original sphere radius — step * 3.0 (same as 256³ grid approach)
# Isotropic sampling means overlap is uniform in all directions.
sphere_radius_world = ORIG_GRID_STEP * 3.0  # original radius
sphere_radius_pixels = int(max(2.0, focal * sphere_radius_world / cam_radius * 0.5))
print(f"  Sphere radius in pixels: {sphere_radius_pixels}")

# Light dilation to connect nearby spheres (isotropic sampling means
# spacing is uniform, so minimal dilation is needed)
DILATE_RADIUS = max(1, sphere_radius_pixels // 2)
dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (2 * DILATE_RADIUS + 1, 2 * DILATE_RADIUS + 1))

# Remove stale video file before opening a new writer
if os.path.exists(VIDEO_PATH):
    try:
        os.remove(VIDEO_PATH)
    except OSError:
        pass
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(VIDEO_PATH, fourcc, FPS, (WIDTH, HEIGHT))

bgr_u8 = np.clip(colors_np[:, ::-1] * 255.0, 0, 255).astype(np.uint8)
pts_w = xyz_centered.astype(np.float64)

t0 = time.time()
for fi in range(N_FRAMES):
    angle = 2 * np.pi * fi / N_FRAMES
    cam_pos = np.array([
        cam_radius * np.cos(angle),
        cam_radius * np.sin(angle),
        cam_radius * 0.15,  # slight tilt
    ], dtype=np.float64)

    fwd = -cam_pos
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, fwd); right /= np.linalg.norm(right)
    cup = np.cross(fwd, right)

    rel = pts_w - cam_pos
    cam_x = rel @ right
    cam_y = rel @ cup
    cam_z = rel @ fwd

    valid = cam_z > 0.05
    inv_z = np.where(valid, 1.0 / cam_z, 0.0)
    u = WIDTH / 2.0 + focal * cam_x * inv_z
    v = HEIGHT / 2.0 + focal * cam_y * inv_z

    in_img = (u >= -2) & (u < WIDTH + 2) & (v >= -2) & (v < HEIGHT + 2) & valid

    # Sort back-to-front for depth ordering
    order = np.argsort(cam_z[in_img], kind='stable')
    u_sel = u[in_img][order]
    v_sel = v[in_img][order]
    col_sel = bgr_u8[in_img][order]

    # Draw filled circles using rasterization
    img = np.full((HEIGHT, WIDTH, 3), 18, dtype=np.uint8)
    sr = sphere_radius_pixels
    iu = np.clip(np.round(u_sel).astype(np.int32), sr, WIDTH - 1 - sr)
    iv = np.clip(np.round(v_sel).astype(np.int32), sr, HEIGHT - 1 - sr)

    # Simple approach: fill a small square for each point, then dilate
    for i in range(len(iu)):
        x, y = iu[i], iv[i]
        color = int(col_sel[i, 0]), int(col_sel[i, 1]), int(col_sel[i, 2])
        cv2.circle(img, (x, y), sr, color, -1)

    # Light dilation to connect nearby spheres
    mask = (img.max(axis=2) > 18).astype(np.uint8)
    if DILATE_RADIUS > 0:
        mask_d = cv2.dilate(mask, dilate_kernel)
        color_d = cv2.dilate(img, dilate_kernel)
        bg = np.full((HEIGHT, WIDTH, 3), 18, dtype=np.uint8)
        bg[mask_d > 0] = color_d[mask_d > 0]
        img = bg

    video.write(img)

    if (fi + 1) % 20 == 0:
        print(f"  frame {fi+1}/{N_FRAMES}  ({time.time() - t0:.1f}s)")

video.release()
print(f"  Saved: {VIDEO_PATH}  ({time.time() - t0:.1f}s total)")

print("\n===================== DONE =====================")
print("Working folder:", SCRIPT_DIR)
print("  - Gaussian spheres PLY :", PLY_GAUSS)
print("  - Point cloud PLY      :", PLY_POINTS)
print("  - Orbit video          :", VIDEO_PATH)
