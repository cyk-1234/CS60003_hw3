"""
Object C (nail clipper NeRF): volume-render weight sampling -> Gaussian spheres + orbit video.

Algorithm:
  1. Build TinyNeRF (positional encoding + 8-layer MLP), load best_nerf.pth
  2. 64^3 coarse scan -> density-weighted center
  3. Fibonacci lattice (50000 directions): ray-march outward from center,
     pick volume-render-weighted surface point per ray
  4. Map raw_color to nice grayscale via sigmoid(raw / scale)
  5. Write 3DGS-format PLY + XYZRGB point cloud PLY
  6. CPU projection orbit video (BLACK background)

All paths in this script are relative paths.
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

os.chdir(os.path.dirname(os.path.abspath(__file__)))

CKPT_PATH = os.path.join("..", "..", "object_C", "outputs", "object_C", "best_nerf.pth")
PLY_GAUSS = "object_c.ply"
PLY_POINTS = "object_c_points.ply"
VIDEO_PATH = "orbit_obj_c.mp4"

print("Working dir :", os.path.relpath(os.getcwd(), os.path.join("..", "..", "..")))
print("Checkpoint  :", os.path.relpath(CKPT_PATH))
print("Output PLY  :", PLY_GAUSS, ",", PLY_POINTS)
print("Output video:", VIDEO_PATH)


class PositionalEncoding(nn.Module):
    def __init__(self, num_frequencies=10):
        super().__init__()
        self.num_frequencies = num_frequencies

    def forward(self, x):
        encodings = [x]
        for i in range(self.num_frequencies):
            for fn in [torch.sin, torch.cos]:
                encodings.append(fn(2.0 ** i * np.pi * x))
        return torch.cat(encodings, dim=-1)


class TinyNeRF(nn.Module):
    def __init__(self, pos_encoding_freqs=10, dir_encoding_freqs=4, hidden_dim=256, num_hidden_layers=8):
        super().__init__()
        self.pos_enc = PositionalEncoding(pos_encoding_freqs)
        self.dir_enc = PositionalEncoding(dir_encoding_freqs)
        pos_input_dim = 3 + 3 * 2 * pos_encoding_freqs
        dir_input_dim = 3 + 3 * 2 * dir_encoding_freqs
        density_layers = [nn.Linear(pos_input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_hidden_layers - 1):
            density_layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        density_layers += [nn.Linear(hidden_dim, hidden_dim + 1)]
        self.density_net = nn.Sequential(*density_layers)
        color_layers = [nn.Linear(hidden_dim + dir_input_dim, hidden_dim // 2), nn.ReLU()]
        color_layers += [nn.Linear(hidden_dim // 2, 3)]
        self.color_net = nn.Sequential(*color_layers)

    def forward(self, positions, directions=None):
        encoded_pos = self.pos_enc(positions)
        h = self.density_net(encoded_pos)
        features = h[..., :-1]
        density = F.softplus(h[..., -1] - 1.0)
        if directions is None:
            directions = torch.zeros_like(positions)
        directions = F.normalize(directions, dim=-1)
        encoded_dir = self.dir_enc(directions)
        raw_color = self.color_net(torch.cat([features, encoded_dir], dim=-1))
        return raw_color, density


# ============================
# 1) Load model
# ============================
print("\n[Step 1/4] Building TinyNeRF and loading weights ...")
model = TinyNeRF()
sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
model.load_state_dict(sd)
model.eval()
del sd
print("  Model ready.")


# ============================
# 2) Coarse center + volume render weight sampling
# ============================
print("\n[Step 2/4] Volume-render weight sampling for surface points ...")
t0 = time.time()

COARSE_RES = 64
axis_c = torch.linspace(-1.5, 1.5, COARSE_RES)
X_c, Y_c, Z_c = torch.meshgrid(axis_c, axis_c, axis_c, indexing="ij")
coarse_pts = torch.stack([X_c.flatten(), Y_c.flatten(), Z_c.flatten()], dim=-1)

dens_coarse = None
d_max = 0.0
with torch.no_grad():
    for i in range(0, coarse_pts.shape[0], 131072):
        _, d = model(coarse_pts[i:i + 131072])
        d_np = d.numpy().flatten()
        d_max = max(d_max, float(d_np.max()))
        dens_coarse = d_np if dens_coarse is None else np.concatenate([dens_coarse, d_np])

coarse_pts_np = coarse_pts.numpy()
above = dens_coarse > d_max * 0.05
ray_origin = (coarse_pts_np[above] * dens_coarse[above, None]).sum(axis=0) / dens_coarse[above].sum()
print(f"  Coarse 64^3 scan: peak density {d_max:.2f}, center {ray_origin} ({time.time()-t0:.1f}s)")

N_RAY = 50000
GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))
idx_r = np.arange(N_RAY)
z_pos = 1 - 2.0 * idx_r / (N_RAY - 1)
theta = GOLDEN_ANGLE * idx_r
r_phi = np.sqrt(1 - z_pos ** 2)
directions = np.stack([r_phi * np.cos(theta), r_phi * np.sin(theta), z_pos], axis=-1)

N_STEPS = 120
radii_all = np.linspace(0.01, 3.0, N_STEPS)
dists = np.concatenate([radii_all[1:] - radii_all[:-1], [radii_all[-1] - radii_all[-2]]])

surface_xyz = []
surface_raw_colors = []
BATCH_SIZE = 500

t0 = time.time()
with torch.no_grad():
    for bs in range(0, N_RAY, BATCH_SIZE):
        be = min(bs + BATCH_SIZE, N_RAY)
        dirs_b = directions[bs:be]
        nb = dirs_b.shape[0]
        all_pts = dirs_b[:, None, :] * radii_all[None, :, None] + ray_origin[None, None, :]
        pts_t = torch.from_numpy(all_pts.reshape(-1, 3).astype(np.float32))
        dirs_rep = np.tile(dirs_b[:, None, :], (1, N_STEPS, 1)).reshape(-1, 3)
        dirs_t = torch.from_numpy(dirs_rep.astype(np.float32))
        raw_color, dens = model(pts_t, dirs_t)
        raw_np = raw_color.numpy().reshape(nb, N_STEPS, 3)
        dens_np = dens.numpy().reshape(nb, N_STEPS)

        for j in range(nb):
            alpha = 1.0 - np.exp(-dens_np[j] * dists)
            T = np.concatenate([[1.0], np.cumprod(1.0 - alpha[:-1] + 1e-10)])
            weights = alpha * T
            w_sum = weights.sum()
            if w_sum > 0.10:
                surf_r = (weights * radii_all).sum() / w_sum
                surf_raw = (weights[:, None] * raw_np[j]).sum(axis=0) / w_sum
                surface_xyz.append(dirs_b[j] * surf_r + ray_origin)
                surface_raw_colors.append(surf_raw)

        if (bs // BATCH_SIZE) % 10 == 0:
            print(f"  vw-sample {be}/{N_RAY} ({time.time()-t0:.1f}s, valid={len(surface_xyz)})")

xyz = np.array(surface_xyz)
raw_colors = np.array(surface_raw_colors)
N = xyz.shape[0]
print(f"\n  Surface points (volume-weighted): {N}/{N_RAY} ({100*N/N_RAY:.1f}%)")

mag_median = np.median(raw_colors.mean(axis=1))
color_scale = mag_median / 0.85
colors_np = 1.0 / (1.0 + np.exp(-raw_colors / color_scale))
print(f"  Color mapping: raw_color/{color_scale:.2f} -> sigmoid (median mag={mag_median:.1f})")

center = xyz.mean(axis=0)
xyz_centered = xyz - center
bbox_min = xyz_centered.min(axis=0)
bbox_max = xyz_centered.max(axis=0)
print(f"  BBox: {bbox_min} ~ {bbox_max}")
print(f"  RGB range: R[{colors_np[:,0].min():.2f}-{colors_np[:,0].max():.2f}] "
      f"G[{colors_np[:,1].min():.2f}-{colors_np[:,1].max():.2f}] "
      f"B[{colors_np[:,2].min():.2f}-{colors_np[:,2].max():.2f}]")


# ============================
# 3) Gaussian sphere PLY + XYZRGB point cloud
# ============================
print(f"\n[Step 3/4] Writing PLY files ({N} points) ...")

idx_sample = np.random.choice(N, min(N, 2000), replace=False)
sample_pts = xyz_centered[idx_sample]
min_dists = []
for sp in sample_pts[:500]:
    d = np.linalg.norm(xyz_centered - sp, axis=1)
    d[d < 1e-5] = 1e9
    min_dists.append(d.min())
char_spacing = float(np.median(min_dists))
sphere_radius_world_units = char_spacing * 1.5
print(f"  Median nearest-neighbor distance: {char_spacing:.5f}, sphere radius: {sphere_radius_world_units:.5f}")

scale_log = np.log(sphere_radius_world_units)
scale_final = np.full((N, 3), scale_log, dtype=np.float32)
rot_final = np.zeros((N, 4), dtype=np.float32); rot_final[:, 0] = 1.0
opacity_final = np.full((N, 1), np.log(0.85 / 0.15), dtype=np.float32)

SH_C0 = 0.28209479177387814
sh_dc = (colors_np.astype(np.float32) - 0.5) / SH_C0

header_lines = [
    "ply", "format binary_little_endian 1.0", f"element vertex {N}",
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
        xyz_f[i:i + 1].tofile(f)
        colors_u8[i:i + 1].tofile(f)
print(f"  Saved: {PLY_POINTS}")


# ============================
# 4) Orbit video - CPU projection with BLACK background
# ============================
print("\n[Step 4/4] Rendering orbit video (Y-axis orbit, 120 frames, BLACK bg) ...")

WIDTH, HEIGHT = 960, 720
N_FRAMES = 120
FPS = 20
BG_VAL = 0  # BLACK background

max_span = max(bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1], bbox_max[2] - bbox_min[2])
fov_deg = 45.0
focal_pix = 0.5 * WIDTH / np.tan(np.deg2rad(fov_deg) / 2.0)
cam_radius = focal_pix * max_span / (0.7 * min(WIDTH, HEIGHT))
print(f"  Object span: {max_span:.2f} | Camera: radius={cam_radius:.2f}, fov={fov_deg}deg, focal={focal_pix:.1f}px")

sphere_radius_pixels = 3
DILATE_RADIUS = max(1, sphere_radius_pixels)
dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE_RADIUS + 1, 2 * DILATE_RADIUS + 1))

if os.path.exists(VIDEO_PATH):
    os.remove(VIDEO_PATH)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(VIDEO_PATH, fourcc, FPS, (WIDTH, HEIGHT))

bgr_u8 = np.clip(colors_np[:, ::-1] * 255.0, 0, 255).astype(np.uint8)
pts_w = xyz_centered.astype(np.float64)

t0 = time.time()
for fi in range(N_FRAMES):
    angle = 2 * np.pi * fi / N_FRAMES
    cam_pos = np.array([
        cam_radius * np.cos(angle), cam_radius * np.sin(angle), cam_radius * 0.15,
    ], dtype=np.float64)

    fwd = -cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, fwd); right /= np.linalg.norm(right)
    cup = np.cross(fwd, right)

    rel = pts_w - cam_pos
    cam_x = rel @ right
    cam_y = rel @ cup
    cam_z = rel @ fwd

    inv_z = np.where(cam_z > 0.01, 1.0 / cam_z, 0.0)
    u = WIDTH / 2.0 + focal_pix * cam_x * inv_z
    v = HEIGHT / 2.0 + focal_pix * cam_y * inv_z

    order = np.argsort(cam_z, kind='stable')
    u_sel = u[order]; v_sel = v[order]; col_sel = bgr_u8[order]

    img = np.full((HEIGHT, WIDTH, 3), BG_VAL, dtype=np.uint8)
    sr = sphere_radius_pixels
    iu = np.clip(np.round(u_sel).astype(np.int32), sr, WIDTH - 1 - sr)
    iv = np.clip(np.round(v_sel).astype(np.int32), sr, HEIGHT - 1 - sr)

    for i in range(len(iu)):
        cv2.circle(img, (int(iu[i]), int(iv[i])), sr,
                   (int(col_sel[i, 0]), int(col_sel[i, 1]), int(col_sel[i, 2])), -1)

    mask = (img.max(axis=2) > 5).astype(np.uint8)
    if DILATE_RADIUS > 0:
        mask_d = cv2.dilate(mask, dilate_kernel)
        color_d = cv2.dilate(img, dilate_kernel)
        bg = np.full((HEIGHT, WIDTH, 3), BG_VAL, dtype=np.uint8)
        bg[mask_d > 0] = color_d[mask_d > 0]
        img = bg

    video.write(img)
    if (fi + 1) % 20 == 0:
        print(f"  frame {fi + 1}/{N_FRAMES} ({time.time()-t0:.1f}s)")

video.release()
print(f"  Saved: {VIDEO_PATH} ({time.time()-t0:.1f}s total)")

print("\n===================== DONE =====================")
print("Outputs:")
print("  - Gaussian spheres PLY :", PLY_GAUSS)
print("  - Point cloud PLY      :", PLY_POINTS)
print("  - Orbit video          :", VIDEO_PATH)
