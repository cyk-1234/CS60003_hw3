"""
Object C: Zero123 + NeRF 3D Reconstruction Pipeline
使用 Zero123 模型从单张图片生成多视角图，然后训练 NeRF
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from omegaconf import OmegaConf
from tqdm import tqdm

# ============================================================
# Configuration
# ============================================================
CKPT_PATH = "/home/yunkechai/桌面/hw3/hw3_1/object_C/load/zero123/stable_zero123.ckpt"
CONFIG_PATH = "/home/yunkechai/桌面/hw3/hw3_1/object_C/load/zero123/sd-objaverse-finetune-c_concat-256.yaml"
INPUT_IMAGE = "/home/yunkechai/桌面/hw3/hw3_1/object_C/fg_white.png"
OUTPUT_DIR = "/home/yunkechai/桌面/hw3/hw3_1/object_C/outputs/object_C"
SWANLOG_DIR = "/home/yunkechai/桌面/hw3/hw3_1/object_C/swanlog"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Training config
NUM_VIEWS = 24
IMG_SIZE = 256
NERF_EPOCHS = 10000
BATCH_SIZE = 4096
N_SAMPLES_COARSE = 64
N_SAMPLES_FINE = 64

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "views"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "renders"), exist_ok=True)

# ============================================================
# SwanLab Setup
# ============================================================
try:
    import swanlab
    swanlab.init(
        project="SingleView3D_ObjectC_Zero123",
        experiment_name="zero123_nerf_v1",
        logdir=SWANLOG_DIR,
        config={
            "model": "stable-zero123",
            "num_views": NUM_VIEWS,
            "nerf_epochs": NERF_EPOCHS,
            "img_size": IMG_SIZE,
        }
    )
    SWANLAB_AVAILABLE = True
    print("[INFO] SwanLab initialized")
except Exception as e:
    SWANLAB_AVAILABLE = False
    print(f"[WARN] SwanLab not available: {e}")

# ============================================================
# Step 0: Download Zero123 checkpoint if not present
# ============================================================
print(f"\n{'='*60}")
print(f"Step 0: Checking Zero123 Checkpoint")
print(f"{'='*60}")

if not os.path.exists(CKPT_PATH):
    print(f"[INFO] Checkpoint not found, downloading from Hugging Face...")
    from huggingface_hub import hf_hub_download
    hf_hub_download(
        repo_id="cvlab/zero123-weights",
        filename="stable_zero123.ckpt",
        local_dir=os.path.dirname(CKPT_PATH),
        local_dir_use_symlinks=False,
    )
    print(f"[INFO] Downloaded to {CKPT_PATH}")
else:
    print(f"[INFO] Checkpoint found at {CKPT_PATH}")

# ============================================================
# Step 1: Load Zero123 Model
# ============================================================
print(f"\n{'='*60}")
print(f"Step 1: Loading Zero123 Model")
print(f"{'='*60}")

sys.path.insert(0, "/tmp/ldm_repo")
sys.path.insert(0, "/tmp/taming-transformers")
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler

# Set conditioning condition
cond_elevation_deg = 0.0
cond_azimuth_deg = 0.0
cond_camera_distance = 1.2

print("[INFO] Loading model config...")
config = OmegaConf.load(CONFIG_PATH)

print("[INFO] Loading checkpoint...")
pl_sd = torch.load(CKPT_PATH, map_location="cpu")
sd = pl_sd["state_dict"]

print("[INFO] Building model...")
model = instantiate_from_config(config.model)
m, u = model.load_state_dict(sd, strict=False)
if len(m) > 0:
    print(f"[INFO] Missing keys: {len(m)}")
if len(u) > 0:
    print(f"[INFO] Unexpected keys: {len(u)}")

# Free up memory
if hasattr(model, 'use_ema') and model.use_ema:
    model.model_ema.copy_to(model.model)
    del model.model_ema

# Don't delete decoder - we need it to decode generated latents
torch.cuda.empty_cache()

# Add custom cc_projection layer for Zero123 (not in base ldm model)
model.cc_projection = nn.Linear(772, 768).to(DEVICE)
with torch.no_grad():
    model.cc_projection.weight.copy_(sd['cc_projection.weight'])
    model.cc_projection.bias.copy_(sd['cc_projection.bias'])

model.eval().to(DEVICE)
print("[INFO] Zero123 model loaded successfully!")

# ============================================================
# Step 2: Prepare Input Conditioning
# ============================================================
print(f"\n{'='*60}")
print(f"Step 2: Preparing Input Conditioning")
print(f"{'='*60}")

# Load and preprocess input image
input_img = Image.open(INPUT_IMAGE).convert("RGB")
input_img = input_img.resize((256, 256), Image.LANCZOS)
input_np = np.array(input_img) / 255.0
input_tensor = torch.tensor(input_np, dtype=torch.float32, device=DEVICE)
input_tensor = input_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, 256, 256]

# Get CLIP embedding (c_crossattn) and VAE latent (c_concat)
with torch.no_grad():
    img_normalized = input_tensor * 2.0 - 1.0  # [-1, 1]
    c_crossattn = model.get_learned_conditioning(img_normalized)  # [1, 768]
    c_crossattn = c_crossattn.unsqueeze(1)  # [1, 1, 768] for cross-attention
    encoder_posterior = model.encode_first_stage(img_normalized)
    c_concat = model.get_first_stage_encoding(encoder_posterior)  # [1, 4, 32, 32]

print(f"[INFO] c_crossattn shape: {c_crossattn.shape}")
print(f"[INFO] c_concat shape: {c_concat.shape}")

# ============================================================
# Step 3: Generate Novel Views using DDIM Sampler + Remove Background
# ============================================================
print(f"\n{'='*60}")
print(f"Step 3: Generating {NUM_VIEWS} Novel Views (with background removal)")
print(f"{'='*60}")


def estimate_bg_color(img_np):
    """Estimate the dominant background color from image border pixels."""
    H, W, _ = img_np.shape
    border = max(2, min(H, W) // 16)
    regions = []
    regions.append(img_np[:border, :].reshape(-1, 3))
    regions.append(img_np[-border:, :].reshape(-1, 3))
    regions.append(img_np[:, :border].reshape(-1, 3))
    regions.append(img_np[:, -border:].reshape(-1, 3))
    border_pixels = np.concatenate(regions, axis=0).astype(np.float32)
    return np.median(border_pixels, axis=0)


def remove_background(img_np, bg_color=None):
    """
    Aggressively remove the background from zero123-generated views.
    Strategy:
      1. Use an edge-connected flood-fill starting from all border pixels so
         any color region that touches the image border is considered bg.
      2. Run the fill in HSV as well as RGB to catch near-white / low-saturation
         variations that the initial RGB distance missed.
      3. Use connected-components on the remaining foreground, keep only the
         largest blob(s) close to the image center so isolated specks are gone.
      4. Erode the foreground mask slightly so color-fringe pixels along the
         object silhouette also become clean white.

    Returns (img_with_white_bg, alpha_mask) as np.uint8 arrays.
    """
    H, W, _ = img_np.shape
    img_f = img_np.astype(np.float32)

    if bg_color is None:
        bg_color = estimate_bg_color(img_np)

    # ---- Mask 1: distance-to-bg_color in RGB + saturation ----
    diff = img_f - bg_color.reshape(1, 1, 3)
    rgb_dist = np.sqrt(np.sum(diff ** 2, axis=-1))

    max_c = np.max(img_f, axis=-1)
    min_c = np.min(img_f, axis=-1)
    saturation = np.where(max_c > 0, (max_c - min_c) / np.maximum(max_c, 1e-3), 0)

    bg_rgb = (rgb_dist < 55) & (saturation * 255 < 35)

    # ---- Mask 2: HSV hue/variance consistency (zero123 bg is usually flat) ----
    # Convert to HSV manually
    try:
        import cv2
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV).astype(np.float32)
    except Exception:
        # Minimal manual HSV — normalized 0..180 hue, 0..255 sat, 0..255 val
        r = img_f[..., 0] / 255.0
        g = img_f[..., 1] / 255.0
        b = img_f[..., 2] / 255.0
        mx = np.max(np.stack([r, g, b], axis=-1), axis=-1)
        mn = np.min(np.stack([r, g, b], axis=-1), axis=-1)
        diff_chroma = mx - mn + 1e-6
        h = np.zeros_like(mx)
        # r == mx
        mask_r = (mx == r)
        h[mask_r] = 60 * (((g - b) / diff_chroma) % 6)[mask_r]
        mask_g = (mx == g) & ~mask_r
        h[mask_g] = 60 * (((b - r) / diff_chroma) + 2)[mask_g]
        mask_b = (mx == b) & ~mask_r & ~mask_g
        h[mask_b] = 60 * (((r - g) / diff_chroma) + 4)[mask_b]
        hsv = np.stack([h, saturation * 255, mx * 255], axis=-1)

    # Background hue from top border
    h_border = hsv[: max(2, H // 16), :, 0]
    s_border = hsv[: max(2, H // 16), :, 1]
    bg_hue = float(np.median(h_border))
    bg_sat = float(np.median(s_border))

    # Angular hue distance (0..180 in OpenCV-style wrapping)
    hue_diff = np.abs(hsv[..., 0] - bg_hue)
    hue_diff = np.minimum(hue_diff, 180.0 - hue_diff)  # wrap around

    # A pixel is "same color as background" if hue matches AND saturation is low
    bg_hsv = (hue_diff < 12) & (hsv[..., 1] < max(40.0, bg_sat + 20))

    # ---- Mask 3: edge-connected flood-fill from the border ----
    # Combine the two rough background estimates, then grow any background
    # region that touches the image border with relaxed thresholds.
    bg_rough = bg_rgb | bg_hsv

    try:
        import cv2
        mask_u8 = (bg_rough.astype(np.uint8)) * 255
        # Fill from all 4 corners + midpoints of each edge
        seeds = [
            (0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1),
            (W // 2, 0), (W // 2, H - 1), (0, H // 2), (W - 1, H // 2),
        ]
        for (sx, sy) in seeds:
            if mask_u8[sy, sx] == 0:
                # Even if the seed isn't already flagged as bg, try flood-fill
                # with a very relaxed tolerance to capture zero123's noisy
                # low-detail flat backgrounds.
                cv2.floodFill(
                    mask_u8, None, (sx, sy), 255,
                    loDiff=(30,) * 3, upDiff=(30,) * 3,
                    flags=4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8),
                )
            else:
                cv2.floodFill(
                    mask_u8, None, (sx, sy), 255,
                    loDiff=(40,) * 3, upDiff=(40,) * 3,
                    flags=4,
                )
        bg_rough = mask_u8 > 127
    except Exception:
        pass

    # ---- Final foreground mask via connected-components ----
    fg_mask = ~bg_rough

    # Keep only the largest connected component(s) near the image center
    try:
        import cv2
        labels = np.zeros_like(fg_mask, dtype=np.int32)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg_mask.astype(np.uint8), connectivity=8
        )
        if num > 1:
            # Sort by area (skip label 0 == background in labels output)
            order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
            # Take the largest blob; if the 2nd largest is >= 15% of the largest,
            # keep both (e.g. two separate parts of the object visible).
            keep_labels = {int(order[0])}
            largest_area = stats[order[0], cv2.CC_STAT_AREA]
            for idx in order[1:]:
                if stats[idx, cv2.CC_STAT_AREA] >= 0.15 * largest_area:
                    keep_labels.add(int(idx))
                else:
                    break

            center = (H // 2, W // 2)
            # Also require the kept blob(s) to be close to the image center
            # (otherwise drop stray blobs near the edges)
            new_fg = np.zeros_like(fg_mask)
            for lbl in keep_labels:
                ys, xs = np.where(labels == lbl)
                if len(ys) == 0:
                    continue
                cy, cx = ys.mean(), xs.mean()
                d = np.sqrt((cy - center[0]) ** 2 + (cx - center[1]) ** 2)
                if d < 0.45 * min(H, W):
                    new_fg |= (labels == lbl)
            fg_mask = new_fg
    except Exception:
        pass

    # Erode foreground by 1 pixel to remove color fringes along the silhouette
    try:
        import cv2
        fg_u8 = fg_mask.astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        fg_u8 = cv2.erode(fg_u8, kernel, iterations=1)
        fg_mask = fg_u8 > 127
    except Exception:
        pass

    # Produce clean image (pure white bg) + alpha mask
    alpha = fg_mask.astype(np.uint8) * 255
    clean = img_np.copy()
    clean[~fg_mask] = [255, 255, 255]

    return clean, alpha


# Create DDIM sampler
sampler = DDIMSampler(model)

# Generate views
views = []
azimuths = np.linspace(0, 360, NUM_VIEWS, endpoint=False)
elevations = [15.0] * NUM_VIEWS

ddim_steps = 50
guidance_scale = 3.0
shape = [4, 32, 32]  # latent shape

# Unconditional embeddings
with torch.no_grad():
    zero_img = torch.zeros_like(img_normalized)
    uc_cross = model.get_learned_conditioning(zero_img)
    uc_cross = uc_cross.unsqueeze(1)  # [1, 1, 768]
    uc_concat = torch.zeros_like(c_concat)

print(f"[INFO] Generating {NUM_VIEWS} views...")
for i, (azim, elev) in enumerate(tqdm(zip(azimuths, elevations), total=NUM_VIEWS)):
    with torch.no_grad():
        # Create camera conditioning T
        # T = [delta_elevation, sin(delta_azimuth), cos(delta_azimuth), delta_distance]
        T = torch.tensor([[
            np.deg2rad((90 - elev) - (90 - cond_elevation_deg)),
            np.sin(np.deg2rad(azim - cond_azimuth_deg)),
            np.cos(np.deg2rad(azim - cond_azimuth_deg)),
            0.0,  # delta distance (we use same distance)
        ]], device=DEVICE, dtype=torch.float32)  # [1, 4]
        T = T.unsqueeze(1)  # [1, 1, 4]

        # Project camera conditioning through cc_projection
        clip_emb = model.cc_projection(
            torch.cat([c_crossattn, T], dim=-1)
        )  # [1, 1, 768]

        # Build conditioning dict
        cond = {
            "c_crossattn": [clip_emb],
            "c_concat": [c_concat],
        }

        # Build unconditional dict
        uc_clip = model.cc_projection(
            torch.cat([uc_cross, torch.zeros_like(T)], dim=-1)
        )
        uncond = {
            "c_crossattn": [uc_clip],
            "c_concat": [uc_concat],
        }

        # Run DDIM sampling
        samples, _ = sampler.sample(
            S=ddim_steps,
            conditioning=cond,
            batch_size=1,
            shape=shape,
            verbose=False,
            unconditional_guidance_scale=guidance_scale,
            unconditional_conditioning=uncond,
            eta=1.0,
        )

        # Decode latents to image
        x_samples = model.decode_first_stage(samples)
        x_samples = torch.clamp((x_samples + 1.0) / 2.0, min=0.0, max=1.0)

        # Convert to numpy image
        img_np = (x_samples[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        # ---- Background removal ----
        clean_np, alpha_np = remove_background(img_np)

        view_img = Image.fromarray(clean_np)
        view_alpha = Image.fromarray(alpha_np, mode="L")

        # Store (clean image, alpha image, azimuth, elevation, radius)
        views.append((view_img, view_alpha, azim, elev, 3.8))

        # Save view (with clean white background) + alpha mask
        view_path = os.path.join(OUTPUT_DIR, "views", f"view_{i:03d}_az{azim:+.0f}_el{elev:+.0f}.png")
        view_img.save(view_path)
        alpha_path = os.path.join(OUTPUT_DIR, "views", f"alpha_{i:03d}_az{azim:+.0f}_el{elev:+.0f}.png")
        view_alpha.save(alpha_path)

        if SWANLAB_AVAILABLE:
            # Log a side-by-side panel: original (top) vs cleaned (bottom)
            panel = Image.new('RGB', (IMG_SIZE * 2, IMG_SIZE))
            panel.paste(Image.fromarray(img_np), (0, 0))
            panel.paste(view_img, (IMG_SIZE, 0))
            swanlab.log(
                {f"zero123_views/view_{i:03d}": swanlab.Image(panel, caption=f"az={azim:.0f}, el={elev:.0f}  orig/clean")},
                step=i
            )

print(f"[INFO] Generated {len(views)} views with clean white background")

# ============================================================
# Step 4: NeRF Training (delegated to retrain_nerf.py)
# ============================================================
# Zero123 多视角视图（纯白背景）已保存到 outputs/object_C/views/。
# 这里通过 subprocess 调用 retrain_nerf.py 完成 NeRF 训练与最终渲染，
# 以便获得更稳定的训练行为（仅从前景区采样、CosineAnnealingLR 调度）。
print(f"\n{'='*60}")
print(f"Step 4: Training NeRF Model (via retrain_nerf.py)")
print(f"{'='*60}")

import subprocess
import sys

retrain_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrain_nerf.py")
print(f"[INFO] Running: python {retrain_script}")
result = subprocess.run([sys.executable, retrain_script], cwd=os.path.dirname(os.path.abspath(__file__)))
if result.returncode != 0:
    raise RuntimeError(f"retrain_nerf.py failed with exit code {result.returncode}")

print(f"\n[INFO] Pipeline complete. Final renders: {OUTPUT_DIR}/renders/")
print(f"[INFO] Best NeRF weights: {OUTPUT_DIR}/best_nerf.pth")

# Early exit — everything else was handled inside retrain_nerf.py
import sys
sys.exit(0)


# ---- Legacy NeRF code (kept only as reference; unreachable) ----
class PositionalEncoding(nn.Module):  # noqa: F811 — intentionally unreachable
    def __init__(self, num_frequencies=10):
        super().__init__()
        self.num_frequencies = num_frequencies

    def forward(self, x):
        encodings = [x]
        for i in range(self.num_frequencies):
            for fn in [torch.sin, torch.cos]:
                encodings.append(fn(2.0 ** i * np.pi * x))
        return torch.cat(encodings, dim=-1)


class TinyNeRF(nn.Module):  # noqa: F811 — intentionally unreachable
    """Improved NeRF with separate density/color networks and view direction conditioning."""
    def __init__(self, pos_encoding_freqs=10, dir_encoding_freqs=4, hidden_dim=256, num_hidden_layers=8):
        super().__init__()
        self.pos_enc = PositionalEncoding(pos_encoding_freqs)
        self.dir_enc = PositionalEncoding(dir_encoding_freqs)
        
        pos_input_dim = 3 + 3 * 2 * pos_encoding_freqs  # 3 + 60 = 63
        dir_input_dim = 3 + 3 * 2 * dir_encoding_freqs   # 3 + 24 = 27
        
        # Density network: position only
        density_layers = []
        density_layers.append(nn.Linear(pos_input_dim, hidden_dim))
        density_layers.append(nn.ReLU())
        for _ in range(num_hidden_layers - 1):
            density_layers.append(nn.Linear(hidden_dim, hidden_dim))
            density_layers.append(nn.ReLU())
        density_layers.append(nn.Linear(hidden_dim, hidden_dim + 1))  # feature + density
        self.density_net = nn.Sequential(*density_layers)
        
        # Color network: position features + view direction
        color_layers = []
        color_layers.append(nn.Linear(hidden_dim + dir_input_dim, hidden_dim // 2))
        color_layers.append(nn.ReLU())
        color_layers.append(nn.Linear(hidden_dim // 2, 3))
        self.color_net = nn.Sequential(*color_layers)
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, positions, directions=None):
        encoded_pos = self.pos_enc(positions)
        h = self.density_net(encoded_pos)
        features = h[..., :-1]
        density = F.softplus(h[..., -1] - 1.0)
        
        if directions is None:
            directions = torch.zeros_like(positions)
        directions = F.normalize(directions, dim=-1)
        encoded_dir = self.dir_enc(directions)
        
        rgb = torch.sigmoid(self.color_net(torch.cat([features, encoded_dir], dim=-1)))
        return rgb, density

model_nerf = TinyNeRF(pos_encoding_freqs=10, hidden_dim=256, num_hidden_layers=8).to(DEVICE)
optimizer = torch.optim.Adam(model_nerf.parameters(), lr=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NERF_EPOCHS, eta_min=1e-5)

# Camera utilities
def get_camera_matrix(azimuth, elevation, radius=3.8, device=DEVICE):
    azim = azimuth * np.pi / 180.0
    elev = elevation * np.pi / 180.0

    x = radius * torch.cos(torch.tensor(elev, device=device, dtype=torch.float32)) * torch.cos(torch.tensor(azim, device=device, dtype=torch.float32))
    y = radius * torch.sin(torch.tensor(elev, device=device, dtype=torch.float32))
    z = radius * torch.cos(torch.tensor(elev, device=device, dtype=torch.float32)) * torch.sin(torch.tensor(azim, device=device, dtype=torch.float32))

    origin = torch.tensor([x, y, z], device=device)

    forward = -origin / torch.norm(origin)
    up = torch.tensor([0.0, 1.0, 0.0], device=device)
    right = torch.cross(up, forward)
    right = right / torch.norm(right)
    up = torch.cross(forward, right)

    c2w = torch.eye(4, device=device)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = forward
    c2w[:3, 3] = origin

    return c2w

def get_rays(H, W, focal, c2w, device=DEVICE):
    i, j = torch.meshgrid(
        torch.arange(W, dtype=torch.float32, device=device),
        torch.arange(H, dtype=torch.float32, device=device),
        indexing='xy'
    )

    dirs = torch.stack([
        (i - W * 0.5) / focal,
        -(j - H * 0.5) / focal,
        -torch.ones_like(i)
    ], dim=-1)

    rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)
    rays_o = c2w[:3, 3].expand(rays_d.shape)

    return rays_o, rays_d

def sample_along_rays(rays_o, rays_d, near=2.0, far=6.0, n_samples=64, randomized=True, device=DEVICE):
    if rays_o.dim() == 2:
        N_rays = rays_o.shape[0]
        t_vals = torch.linspace(near, far, n_samples, device=device)
        if randomized:
            mids = 0.5 * (t_vals[1:] + t_vals[:-1])
            upper = torch.cat([mids, t_vals[-1:]], dim=-1)
            lower = torch.cat([t_vals[:1], mids], dim=-1)
            t_rand = torch.rand(N_rays, n_samples, device=device)
            t_vals = lower + (upper - lower) * t_rand
        else:
            t_vals = t_vals[None, :].expand(N_rays, -1)
        pts = rays_o[:, None, :] + rays_d[:, None, :] * t_vals[..., None]
        return pts, t_vals
    else:
        H, W = rays_o.shape[:2]
        t_vals = torch.linspace(near, far, n_samples, device=device)
        if randomized:
            mids = 0.5 * (t_vals[1:] + t_vals[:-1])
            upper = torch.cat([mids, t_vals[-1:]], dim=-1)
            lower = torch.cat([t_vals[:1], mids], dim=-1)
            t_rand = torch.rand(H, W, n_samples, device=device)
            t_vals = lower + (upper - lower) * t_rand
        pts = rays_o[..., None, :] + rays_d[..., None, :] * t_vals[..., None]
        return pts, t_vals

def volume_render(rgb, density, t_vals, rays_d):
    if rgb.dim() == 4:
        dists = torch.cat([
            t_vals[..., 1:] - t_vals[..., :-1],
            torch.full(t_vals[..., :1].shape, 1e10, device=t_vals.device)
        ], dim=-1)
        alpha = 1.0 - torch.exp(-density * dists)
        weights = alpha * torch.cumprod(
            torch.cat([torch.ones(*alpha.shape[:-1], 1, device=alpha.device), 1.0 - alpha + 1e-10], dim=-1),
            dim=-1
        )[..., :-1]
        rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
        depth_map = torch.sum(weights * t_vals, dim=-1)
        acc_map = torch.sum(weights, dim=-1)
        return rgb_map, depth_map, acc_map
    else:
        dists = torch.cat([
            t_vals[..., 1:] - t_vals[..., :-1],
            torch.full(t_vals[..., :1].shape, 1e10, device=t_vals.device)
        ], dim=-1)
        alpha = 1.0 - torch.exp(-density * dists)
        weights = alpha * torch.cumprod(
            torch.cat([torch.ones(*alpha.shape[:-1], 1, device=alpha.device), 1.0 - alpha + 1e-10], dim=-1),
            dim=-1
        )[..., :-1]
        rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
        depth_map = torch.sum(weights * t_vals, dim=-1)
        acc_map = torch.sum(weights, dim=-1)
        return rgb_map, depth_map, acc_map


def render_with_bg(rgb, acc, bg_color=(1.0, 1.0, 1.0)):
    """Composite rendered RGB with background color using accumulated opacity."""
    bg = torch.tensor(bg_color, device=rgb.device, dtype=rgb.dtype)
    return rgb + (1.0 - acc[..., None]) * bg

# Prepare training data: (image, alpha mask, pose)
H = W = IMG_SIZE
focal = IMG_SIZE * 1.2

train_images = []
train_alphas = []
train_poses = []
for (view_img, view_alpha, azim, elev, radius) in views:
    img = view_img.resize((W, H), Image.LANCZOS)
    alpha = view_alpha.resize((W, H), Image.LANCZOS)
    img_tensor = torch.tensor(np.array(img) / 255.0, dtype=torch.float32, device=DEVICE)
    alpha_tensor = torch.tensor(np.array(alpha) / 255.0, dtype=torch.float32, device=DEVICE)
    train_images.append(img_tensor)
    train_alphas.append(alpha_tensor)
    c2w = get_camera_matrix(azim, elev, radius, device=DEVICE)
    train_poses.append(c2w)

print(f"[INFO] Training data: {len(train_images)} images at {H}x{W}")

# Training loop — samples ONLY from foreground pixels (alpha > 0).
# This makes sure the NeRF never has to explain any background color.
best_loss = float('inf')
for epoch in range(NERF_EPOCHS):
    idx = np.random.randint(0, len(train_images))
    target_img = train_images[idx]
    target_alpha = train_alphas[idx]
    pose = train_poses[idx]

    rays_o, rays_d = get_rays(H, W, focal, pose, device=DEVICE)

    # Restrict sampling to pixels where the alpha mask says "foreground".
    fg_coords = (target_alpha > 0.25).nonzero(as_tuple=False)  # (N, 2) — (row, col)
    if fg_coords.shape[0] < BATCH_SIZE:
        # Fallback: sample from the whole image
        coords_all = torch.stack(torch.meshgrid(
            torch.arange(H, device=DEVICE),
            torch.arange(W, device=DEVICE),
            indexing='ij'
        ), dim=-1).reshape(-1, 2)
        select_idx = torch.randperm(coords_all.shape[0], device=DEVICE)[:BATCH_SIZE]
        select_coords = coords_all[select_idx]
    else:
        select_idx = torch.randperm(fg_coords.shape[0], device=DEVICE)[:BATCH_SIZE]
        select_coords = fg_coords[select_idx]

    rays_o_flat = rays_o[select_coords[:, 0], select_coords[:, 1]]
    rays_d_flat = rays_d[select_coords[:, 0], select_coords[:, 1]]
    rays_d_norm = F.normalize(rays_d_flat, dim=-1)
    target_rgb = target_img[select_coords[:, 0], select_coords[:, 1]]

    # Coarse sampling
    pts, t_vals = sample_along_rays(rays_o_flat, rays_d_flat, n_samples=N_SAMPLES_COARSE, device=DEVICE)
    pts_flat = pts.reshape(-1, 3)
    dirs_flat = rays_d_norm[:, None, :].expand(-1, N_SAMPLES_COARSE, -1).reshape(-1, 3)

    rgb, density = model_nerf(pts_flat, dirs_flat)
    rgb = rgb.reshape(BATCH_SIZE, N_SAMPLES_COARSE, 3)
    density = density.reshape(BATCH_SIZE, N_SAMPLES_COARSE)

    pred_rgb, _, _ = volume_render(rgb, density, t_vals, rays_d_flat)
    # No background composite on foreground pixels — we supervise raw RGB directly.
    loss = F.mse_loss(pred_rgb, target_rgb)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model_nerf.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    if epoch % 50 == 0 or epoch == NERF_EPOCHS - 1:
        psnr = -10.0 * np.log10(loss.item() + 1e-8)
        print(f"Epoch {epoch:4d}/{NERF_EPOCHS} | Loss: {loss.item():.6f} | PSNR: {psnr:.2f} dB")

        if SWANLAB_AVAILABLE:
            swanlab.log({
                'train/loss': loss.item(),
                'train/psnr': psnr,
                'train/lr': scheduler.get_last_lr()[0],
            }, step=epoch)

        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(model_nerf.state_dict(), os.path.join(OUTPUT_DIR, "best_nerf.pth"))

    # Render full views for visualization
    if epoch % 200 == 0 or epoch == NERF_EPOCHS - 1:
        with torch.no_grad():
            render_azims = [0, 90, 180, 270]
            render_images = []
            for r_azim in render_azims:
                r_pose = get_camera_matrix(r_azim, 15.0, 3.8, device=DEVICE)
                r_rays_o, r_rays_d = get_rays(H, W, focal, r_pose, device=DEVICE)

                r_pts, r_t_vals = sample_along_rays(r_rays_o, r_rays_d, n_samples=128, randomized=False, device=DEVICE)
                r_pts_flat = r_pts.reshape(-1, 3)
                r_dirs_norm = F.normalize(r_rays_d, dim=-1)
                r_dirs_flat = r_dirs_norm[..., None, :].expand(-1, -1, 128, -1).reshape(-1, 3)

                r_rgb_chunks = []
                r_density_chunks = []
                chunk_size = H * W
                for c in range(0, r_pts_flat.shape[0], chunk_size):
                    chunk_pts = r_pts_flat[c:c + chunk_size]
                    chunk_dirs = r_dirs_flat[c:c + chunk_size]
                    chunk_rgb, chunk_density = model_nerf(chunk_pts, chunk_dirs)
                    r_rgb_chunks.append(chunk_rgb)
                    r_density_chunks.append(chunk_density)

                r_rgb = torch.cat(r_rgb_chunks, dim=0).reshape(H, W, 128, 3)
                r_density = torch.cat(r_density_chunks, dim=0).reshape(H, W, 128)

                r_pred, r_depth, r_acc = volume_render(r_rgb, r_density, r_t_vals, r_rays_d)
                r_pred_bg = render_with_bg(r_pred, r_acc)

                render_np = (r_pred_bg.cpu().numpy() * 255).astype(np.uint8)

                # ---- Post-process: force low-acc regions to pure white ----
                # This eliminates residual colored noise in the background.
                acc_np = r_acc.cpu().numpy()
                bg_fg_mask = acc_np < 0.15
                # Also apply connected-components to keep only the main object
                try:
                    import cv2
                    fg_u8 = (~bg_fg_mask).astype(np.uint8) * 255
                    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
                    if num > 1:
                        keep = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
                        final_fg = (labels == keep)
                        # small morphological dilate to restore fringe
                        final_fg_u8 = final_fg.astype(np.uint8) * 255
                        final_fg_u8 = cv2.dilate(final_fg_u8, np.ones((3, 3), np.uint8), iterations=1)
                        final_fg = final_fg_u8 > 127
                        render_np[~final_fg] = [255, 255, 255]
                    else:
                        render_np[bg_fg_mask] = [255, 255, 255]
                except Exception:
                    render_np[bg_fg_mask] = [255, 255, 255]

                render_img = Image.fromarray(render_np)
                render_images.append(render_img)

                render_path = os.path.join(OUTPUT_DIR, "renders", f"epoch{epoch:04d}_az{r_azim:+.0f}.png")
                render_img.save(render_path)

            # Log as single panel with grid of 4 views (2x2), using step for slider
            if SWANLAB_AVAILABLE:
                grid = Image.new('RGB', (W * 2, H * 2))
                for i, img in enumerate(render_images):
                    row, col = i // 2, i % 2
                    grid.paste(img, (col * W, row * H))
                swanlab.log({
                    "render/views": swanlab.Image(grid, caption=f"Epoch {epoch}")
                }, step=epoch)

print(f"\n[INFO] Training complete! Best loss: {best_loss:.6f}")

# ============================================================
# Step 5: Final Renderings
# ============================================================
print(f"\n{'='*60}")
print(f"Step 5: Generating Final Renderings")
print(f"{'='*60}")

with torch.no_grad():
    final_azims = np.linspace(0, 360, 24, endpoint=False)
    final_images = []
    for i, f_azim in enumerate(final_azims):
        f_pose = get_camera_matrix(f_azim, 15.0, 3.8, device=DEVICE)
        f_rays_o, f_rays_d = get_rays(H, W, focal, f_pose, device=DEVICE)

        f_pts, f_t_vals = sample_along_rays(f_rays_o, f_rays_d, n_samples=128, randomized=False, device=DEVICE)
        f_pts_flat = f_pts.reshape(-1, 3)
        f_dirs_norm = F.normalize(f_rays_d, dim=-1)
        f_dirs_flat = f_dirs_norm[..., None, :].expand(-1, -1, 128, -1).reshape(-1, 3)

        f_rgb_chunks = []
        f_density_chunks = []
        chunk_size = H * W
        for c in range(0, f_pts_flat.shape[0], chunk_size):
            chunk_pts = f_pts_flat[c:c + chunk_size]
            chunk_dirs = f_dirs_flat[c:c + chunk_size]
            chunk_rgb, chunk_density = model_nerf(chunk_pts, chunk_dirs)
            f_rgb_chunks.append(chunk_rgb)
            f_density_chunks.append(chunk_density)

        f_rgb = torch.cat(f_rgb_chunks, dim=0).reshape(H, W, 128, 3)
        f_density = torch.cat(f_density_chunks, dim=0).reshape(H, W, 128)

        f_pred, _, f_acc = volume_render(f_rgb, f_density, f_t_vals, f_rays_d)
        f_pred_bg = render_with_bg(f_pred, f_acc)

        f_np = (f_pred_bg.cpu().numpy() * 255).astype(np.uint8)

        # ---- Post-process: force low-acc regions to pure white ----
        f_acc_np = f_acc.cpu().numpy()
        f_bg_mask = f_acc_np < 0.15
        try:
            import cv2
            f_fg_u8 = (~f_bg_mask).astype(np.uint8) * 255
            num, labels, stats, _ = cv2.connectedComponentsWithStats(f_fg_u8, connectivity=8)
            if num > 1:
                keep = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
                f_final_fg = (labels == keep)
                f_final_fg_u8 = f_final_fg.astype(np.uint8) * 255
                f_final_fg_u8 = cv2.dilate(f_final_fg_u8, np.ones((3, 3), np.uint8), iterations=1)
                f_final_fg = f_final_fg_u8 > 127
                f_np[~f_final_fg] = [255, 255, 255]
            else:
                f_np[f_bg_mask] = [255, 255, 255]
        except Exception:
            f_np[f_bg_mask] = [255, 255, 255]

        f_img = Image.fromarray(f_np)
        final_images.append(f_img)

        f_path = os.path.join(OUTPUT_DIR, "renders", f"final_az{f_azim:+.0f}.png")
        f_img.save(f_path)

    # Log final renders as a grid
    if SWANLAB_AVAILABLE:
        # 6x4 grid of final 24 views
        final_grid = Image.new('RGB', (W * 6, H * 4))
        for i, img in enumerate(final_images):
            row, col = i // 6, i % 6
            final_grid.paste(img, (col * W, row * H))
        swanlab.log({
            "final/views": swanlab.Image(final_grid, caption="Final 24 views")
        }, step=NERF_EPOCHS)

print(f"\n[INFO] All outputs saved to: {OUTPUT_DIR}")
print(f"[INFO] SwanLab: https://swanlab.cn/@chaiyk/SingleView3D_ObjectC_Zero123")

if SWANLAB_AVAILABLE:
    swanlab.finish()