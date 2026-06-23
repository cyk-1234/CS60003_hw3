"""
重新训练 NeRF：基于 Zero123 生成的去背景视图（纯白背景）。
- 训练：50% 前景（alpha > 0.3）+ 50% 背景（alpha ≤ 0.05）混合采样，背景 target = 纯白，Adam + CosineAnnealingLR
- 验证：固定 4 个视角（az=0,90,180,270，从对应视图中取像素），计算 MSE/PSNR
- 可视化：每 200 epoch 渲染并保存 4 张视角图；训练结束绘制 loss/psnr 曲线图保存
- 渲染后处理：NeRF 原始 RGB 检测距白色 < 30 的像素为背景候选，连通域分析保留中心最大彩色块，其余置红 (255,0,0)

运行方式：
    python retrain_nerf.py
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_VIEWS = 24
H = W = 256
focal = H * 1.2
NERF_EPOCHS = 10000
BATCH_SIZE = 2048
N_SAMPLES_COARSE = 64
OUTPUT_DIR = "/home/yunkechai/桌面/hw3/hw3_1/object_C/outputs/object_C"
RENDER_DIR = os.path.join(OUTPUT_DIR, "renders")
os.makedirs(RENDER_DIR, exist_ok=True)

# ------- SwanLab 初始化 -------
SWANLAB_AVAILABLE = False
try:
    import swanlab
    swanlab.init(
        project="SingleView3D_ObjectC_Zero123",
        experiment_name="nerf_retrain_v1",
        config={
            "nerf_epochs": NERF_EPOCHS,
            "batch_size": BATCH_SIZE,
            "n_samples_coarse": N_SAMPLES_COARSE,
        },
    )
    SWANLAB_AVAILABLE = True
    print("[INFO] SwanLab initialized.")
except Exception as e:
    print(f"[WARN] SwanLab not available: {e}")


# ------- Positional encoding & NeRF model -------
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

        density_layers = []
        density_layers.append(nn.Linear(pos_input_dim, hidden_dim))
        density_layers.append(nn.ReLU())
        for _ in range(num_hidden_layers - 1):
            density_layers.append(nn.Linear(hidden_dim, hidden_dim))
            density_layers.append(nn.ReLU())
        density_layers.append(nn.Linear(hidden_dim, hidden_dim + 1))
        self.density_net = nn.Sequential(*density_layers)

        color_layers = []
        color_layers.append(nn.Linear(hidden_dim + dir_input_dim, hidden_dim // 2))
        color_layers.append(nn.ReLU())
        color_layers.append(nn.Linear(hidden_dim // 2, 3))
        self.color_net = nn.Sequential(*color_layers)

    def forward(self, positions, directions=None):
        encoded_pos = self.pos_enc(positions)
        h = self.density_net(encoded_pos)
        features = h[..., :-1]
        density = F.softplus(h[..., -1] - 3.0)

        if directions is None:
            directions = torch.zeros_like(positions)
        directions = F.normalize(directions, dim=-1)
        encoded_dir = self.dir_enc(directions)

        rgb = torch.sigmoid(self.color_net(torch.cat([features, encoded_dir], dim=-1)))
        return rgb, density


# ------- Camera helpers -------
def get_camera_matrix(azimuth, elevation, radius=3.8, device=DEVICE):
    azim = azimuth * np.pi / 180.0
    elev = elevation * np.pi / 180.0
    x = radius * torch.cos(torch.tensor(elev, device=device, dtype=torch.float32)) \
        * torch.cos(torch.tensor(azim, device=device, dtype=torch.float32))
    y = radius * torch.sin(torch.tensor(elev, device=device, dtype=torch.float32))
    z = radius * torch.cos(torch.tensor(elev, device=device, dtype=torch.float32)) \
        * torch.sin(torch.tensor(azim, device=device, dtype=torch.float32))
    origin = torch.tensor([x, y, z], device=device, dtype=torch.float32)

    forward = -origin / torch.norm(origin)
    up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)
    right = torch.cross(up, forward)
    right = right / torch.norm(right)
    up = torch.cross(forward, right)

    c2w = torch.eye(4, device=device, dtype=torch.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = forward
    c2w[:3, 3] = origin
    return c2w


def get_rays(H, W, focal, c2w):
    i, j = torch.meshgrid(
        torch.arange(W, device=c2w.device, dtype=torch.float32),
        torch.arange(H, device=c2w.device, dtype=torch.float32),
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


def volume_render(rgb, density, t_vals):
    # 最后一格距离与前一格同大，避免 1e10 × density 导致 alpha 恒=1 的 bug
    delta = t_vals[..., 1:] - t_vals[..., :-1]
    last = delta[..., -1:] if delta.shape[-1] > 0 else torch.full(t_vals[..., :1].shape, 1e-2, device=t_vals.device)
    dists = torch.cat([delta, last], dim=-1)
    alpha = 1.0 - torch.exp(-density * dists)
    # transmittance 初始化 + 累积
    transmittance = torch.cat([
        torch.ones(*alpha.shape[:-1], 1, device=alpha.device),
        torch.cumprod(1.0 - alpha + 1e-10, dim=-1)
    ], dim=-1)
    weights = alpha * transmittance[..., :-1]
    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
    acc_map = torch.sum(weights, dim=-1)
    return rgb_map, acc_map


def sample_rays(rays_o, rays_d, n_samples, randomized, near=2.0, far=6.0):
    N = rays_o.shape[0]
    t = torch.linspace(near, far, n_samples, device=rays_o.device).expand(N, n_samples).clone()
    if randomized:
        mid = 0.5 * (t[..., 1:] + t[..., :-1])
        upper = torch.cat([mid, t[..., -1:]], dim=-1)
        lower = torch.cat([t[..., :1], mid], dim=-1)
        t_rand = torch.rand_like(t)
        t = lower + (upper - lower) * t_rand
    pts = rays_o[:, None, :] + rays_d[:, None, :] * t[..., None]
    return pts, t


# ------- Background removal (re-run on every view) -------
def remove_bg_strong(img_np):
    """健壮背景去除：
    - 从图像边界采样估计主背景色；
    - 对距背景色近的像素打标签；
    - 通过 connected-components 仅保留中心附近最大的连通前景块；
    - 将非前景像素强制置白。
    """
    H, W, _ = img_np.shape
    img_f = img_np.astype(np.float32)

    border = max(3, min(H, W) // 12)
    border_pixels = np.concatenate([
        img_f[:border, :].reshape(-1, 3),
        img_f[-border:, :].reshape(-1, 3),
        img_f[:, :border].reshape(-1, 3),
        img_f[:, -border:].reshape(-1, 3),
    ], axis=0)
    bg_color = np.median(border_pixels, axis=0)

    diff = img_f - bg_color.reshape(1, 1, 3)
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))

    max_c = np.max(img_f, axis=-1)
    min_c = np.min(img_f, axis=-1)
    saturation = np.where(max_c > 0, (max_c - min_c) / np.maximum(max_c, 1e-3), 0.0)

    bg_mask = (dist < 50) | (saturation * 255 < 18)

    try:
        import cv2
        mask_u8 = bg_mask.astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)
        bg_mask = mask_u8 > 127
    except Exception:
        pass

    fg_mask = ~bg_mask

    try:
        import cv2
        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg_mask.astype(np.uint8), connectivity=8
        )
        if num > 1:
            order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
            keep_mask = np.zeros_like(fg_mask)
            largest_area = float(stats[order[0], cv2.CC_STAT_AREA])
            for idx in order:
                area = float(stats[idx, cv2.CC_STAT_AREA])
                cx = stats[idx, cv2.CC_STAT_LEFT] + stats[idx, cv2.CC_STAT_WIDTH] / 2
                cy = stats[idx, cv2.CC_STAT_TOP] + stats[idx, cv2.CC_STAT_HEIGHT] / 2
                close_to_center = (W * 0.25 < cx < W * 0.75) and (H * 0.25 < cy < H * 0.75)
                if idx == order[0] or (area >= 0.15 * largest_area and close_to_center):
                    keep_mask |= (labels == idx)
            fg_mask = keep_mask
    except Exception:
        pass

    clean = img_np.copy()
    clean[~fg_mask] = [255, 255, 255]
    alpha = fg_mask.astype(np.uint8) * 255
    return clean, alpha


def load_train_data():
    images, alphas, poses = [], [], []
    # 视图文件命名为 view_{idx:03d}_az{az:+.0f}_el+15.png，与 train_zero123_nerf.py 一致
    for i in range(NUM_VIEWS):
        az = (360.0 / NUM_VIEWS) * i
        path = os.path.join(OUTPUT_DIR, "views", f"view_{i:03d}_az{az:+.0f}_el+15.png")
        img_pil = Image.open(path).convert("RGB")
        img_np = np.array(img_pil)
        clean, alpha = remove_bg_strong(img_np)
        img_tensor = torch.tensor(clean / 255.0, dtype=torch.float32, device=DEVICE)
        alpha_tensor = torch.tensor(alpha / 255.0, dtype=torch.float32, device=DEVICE)
        images.append(img_tensor)
        alphas.append(alpha_tensor)
        poses.append(get_camera_matrix(az, 15.0, 3.8, device=DEVICE))
    print(f"Loaded {len(images)} training views.")
    return images, alphas, poses


# ------- Rendering helpers -------
def render_view(model, azimuth, elevation=15.0, radius=3.8, n_samples=128, chunk=4096):
    """渲染一张 256x256 的视图。
    - 体渲染得到 raw_rgb
    - 用颜色距离 (与白色差) 找非白像素作为前景候选
    - 通过连通域只保留中心附近最大的彩色连通块，其余置红 (255,0,0)
    """
    with torch.no_grad():
        pose = get_camera_matrix(azimuth, elevation, radius, device=DEVICE)
        r_o, r_d = get_rays(H, W, focal, pose)

        pred_all = []
        for c in range(0, H * W, chunk):
            idx_chunk = torch.arange(c, min(c + chunk, H * W), device=DEVICE)
            chunk_o = r_o.reshape(-1, 3)[idx_chunk]
            chunk_d = r_d.reshape(-1, 3)[idx_chunk]
            pts_c, t_c = sample_rays(chunk_o, chunk_d, n_samples, randomized=False)
            dirs_c = F.normalize(chunk_d, dim=-1)[:, None, :] \
                .expand(-1, n_samples, -1).reshape(-1, 3)

            rgb_c, dens_c = model(pts_c.reshape(-1, 3), dirs_c)
            rgb_c = rgb_c.reshape(-1, n_samples, 3)
            dens_c = dens_c.reshape(-1, n_samples)
            pred_c, _ = volume_render(rgb_c, dens_c, t_c)
            pred_all.append(pred_c)

        pred_all = torch.cat(pred_all, dim=0).reshape(H, W, 3)
        rgb_np = torch.clamp(pred_all, 0.0, 1.0).cpu().numpy()

    render_np = (rgb_np * 255.0).astype(np.uint8)

    # 连通域分析：找出非白色的最大连通块（即物体），其余置黑
    try:
        import cv2
        # 与白色 (255,255,255) 的距离作为前景判据
        diff = render_np.astype(np.float32) - np.array([255, 255, 255], dtype=np.float32)
        dist_to_white = np.sqrt(np.sum(diff ** 2, axis=-1))
        fg_mask = dist_to_white > 30

        fg_mask_u8 = fg_mask.astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask_u8, connectivity=8)
        if num > 1:
            # 选择中心附近、面积最大的连通块作为前景
            areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
            cx = stats[1:, cv2.CC_STAT_LEFT] + stats[1:, cv2.CC_STAT_WIDTH] / 2
            cy = stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT] / 2
            center_bonus = np.exp(-((cx - W / 2) ** 2 + (cy - H / 2) ** 2) / (W * H / 8))
            scores = areas * (0.5 + center_bonus)
            best = int(np.argmax(scores)) + 1
            keep = (labels == best)
            render_np[~keep] = [255, 0, 0]
        else:
            render_np[:] = [255, 0, 0]
    except Exception:
        pass

    return render_np


# ------- Validation: evaluate on fixed 4 views (foreground pixels only) -------
def validate(model, images, alphas, val_azims):
    """
    对指定的一组验证视角计算像素级 MSE 与 PSNR（仅前景像素）。
    返回 (mse, psnr) 为所有前景像素平均。
    """
    az_to_idx = {int((360.0 / NUM_VIEWS) * i): i for i in range(NUM_VIEWS)}
    with torch.no_grad():
        mse_total, psnr_total, n_total = 0.0, 0.0, 0
        for az in val_azims:
            idx = az_to_idx.get(int(az), None)
            if idx is None:
                continue
            pose = get_camera_matrix(az, 15.0, 3.8, device=DEVICE)
            r_o, r_d = get_rays(H, W, focal, pose)

            target_img = images[idx]
            target_alpha = alphas[idx]

            fg_mask = target_alpha.reshape(-1) > 0.3
            if fg_mask.sum() == 0:
                continue
            fg_idx = fg_mask.nonzero(as_tuple=False).squeeze(-1)

            preds = []
            targets = []
            chunk = 4096
            for c in range(0, fg_idx.numel(), chunk):
                sel = fg_idx[c:c + chunk]
                chunk_o = r_o.reshape(-1, 3)[sel]
                chunk_d = r_d.reshape(-1, 3)[sel]
                pts_c, t_c = sample_rays(chunk_o, chunk_d, 128, randomized=False)
                dirs_c = F.normalize(chunk_d, dim=-1)[:, None, :] \
                    .expand(-1, 128, -1).reshape(-1, 3)
                rgb_c, dens_c = model(pts_c.reshape(-1, 3), dirs_c)
                rgb_c = rgb_c.reshape(-1, 128, 3)
                dens_c = dens_c.reshape(-1, 128)
                pred_c, _ = volume_render(rgb_c, dens_c, t_c)
                preds.append(pred_c)
                targets.append(target_img.reshape(-1, 3)[sel])

            preds = torch.cat(preds, dim=0)
            targets = torch.cat(targets, dim=0)
            mse = F.mse_loss(preds, targets).item()
            psnr = -10.0 * np.log10(mse + 1e-8)
            n = preds.shape[0]
            mse_total += mse * n
            psnr_total += psnr * n
            n_total += n

        if n_total == 0:
            return 0.0, 0.0
        return mse_total / n_total, psnr_total / n_total


# ------- Curve drawing -------
def draw_curves(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    train_steps, train_losses = history["train_step"], history["train_loss"]
    axes[0].plot(train_steps, train_losses, label="train loss", linewidth=1.2)
    if history.get("val_loss"):
        axes[0].plot(history["val_step"], history["val_loss"], 'o-', label="val loss", markersize=4, linewidth=1.2)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("MSE")
    axes[0].set_title("Loss Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(train_steps, history["train_psnr"], label="train psnr", linewidth=1.2)
    if history.get("val_psnr"):
        axes[1].plot(history["val_step"], history["val_psnr"], 'o-', label="val psnr", markersize=4, linewidth=1.2)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("PSNR Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=140)
    plt.close(fig)
    print(f"Saved training curves: {save_path}")


def train():
    images, alphas, poses = load_train_data()

    model = TinyNeRF().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NERF_EPOCHS, eta_min=1e-5)

    val_azims = [0, 90, 180, 270]

    history = {
        "train_step": [],
        "train_loss": [],
        "train_psnr": [],
        "val_step": [],
        "val_loss": [],
        "val_psnr": [],
    }

    best_loss = float('inf')
    for epoch in tqdm(range(NERF_EPOCHS), desc="NeRF train"):
        idx = np.random.randint(0, len(images))
        target_img = images[idx]
        target_alpha = alphas[idx]
        pose = poses[idx]

        rays_o, rays_d = get_rays(H, W, focal, pose)
        flat_img = target_img.reshape(-1, 3)
        flat_alpha = target_alpha.reshape(-1)

        # 前景：alpha > 0.3 ； 背景：alpha <= 0.05
        fg_indices = (flat_alpha > 0.3).nonzero(as_tuple=False).squeeze(-1)
        bg_indices = (flat_alpha <= 0.05).nonzero(as_tuple=False).squeeze(-1)

        if fg_indices.numel() == 0 or bg_indices.numel() == 0:
            continue

        # 每批：50% 前景（监督物体色） + 50% 背景（监督白色）
        half_batch = BATCH_SIZE // 2
        fg_sel = torch.randint(0, fg_indices.numel(), (half_batch,), device=DEVICE)
        bg_sel = torch.randint(0, bg_indices.numel(), (half_batch,), device=DEVICE)
        batch_idx = torch.cat([fg_indices[fg_sel], bg_indices[bg_sel]], dim=0)

        rays_o_batch = rays_o.reshape(-1, 3)[batch_idx]
        rays_d_batch = rays_d.reshape(-1, 3)[batch_idx]
        # 训练视图已去背景，目标 RGB 直接取自 images：前景=物体色，背景=白色
        target_rgb_batch = flat_img[batch_idx].clone()

        pts, t_vals = sample_rays(rays_o_batch, rays_d_batch, N_SAMPLES_COARSE, randomized=True)
        dirs_expand = F.normalize(rays_d_batch, dim=-1)[:, None, :] \
            .expand(-1, N_SAMPLES_COARSE, -1).reshape(-1, 3)

        rgb, density = model(pts.reshape(-1, 3), dirs_expand)
        rgb = rgb.reshape(BATCH_SIZE, N_SAMPLES_COARSE, 3)
        density = density.reshape(BATCH_SIZE, N_SAMPLES_COARSE)

        pred_rgb, _ = volume_render(rgb, density, t_vals)
        loss = F.mse_loss(pred_rgb, target_rgb_batch)
        # 轻微惩罚背景光线的 density，让背景区域透明
        bg_density = density[half_batch:]
        loss = loss + 0.001 * bg_density.mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 50 == 0 or epoch == NERF_EPOCHS - 1:
            psnr = -10.0 * np.log10(loss.item() + 1e-8)
            history["train_step"].append(epoch)
            history["train_loss"].append(loss.item())
            history["train_psnr"].append(psnr)

            if SWANLAB_AVAILABLE:
                swanlab.log({
                    "train/loss": loss.item(),
                    "train/psnr": psnr,
                }, step=epoch)

        if epoch % 200 == 0 or epoch == NERF_EPOCHS - 1:
            val_mse, val_psnr = validate(model, images, alphas, val_azims)
            history["val_step"].append(epoch)
            history["val_loss"].append(val_mse)
            history["val_psnr"].append(val_psnr)
            tqdm.write(
                f"epoch {epoch:5d} | train loss={loss.item():.6f} "
                f"psnr={-10.0 * np.log10(loss.item() + 1e-8):.2f} "
                f"| val mse={val_mse:.6f} psnr={val_psnr:.2f}"
            )

            if SWANLAB_AVAILABLE:
                swanlab.log({
                    "val/mse": val_mse,
                    "val/psnr": val_psnr,
                }, step=epoch)

            render_paths = []
            for az in val_azims:
                render_np = render_view(model, az, n_samples=128)
                p = os.path.join(RENDER_DIR, f"epoch{epoch:04d}_az{az:+.0f}.png")
                Image.fromarray(render_np).save(p)
                render_paths.append((az, p))

            if SWANLAB_AVAILABLE:
                for az, p in render_paths:
                    swanlab.log({f"render/az{az:+.0f}": swanlab.Image(p)}, step=epoch)

            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_nerf.pth"))

    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "final_nerf.pth"))
    print(f"Training finished. Best loss: {best_loss:.6f}")

    print("Generating final 24 views...")
    for i in range(NUM_VIEWS):
        az = (360.0 / NUM_VIEWS) * i
        render_np = render_view(model, az, n_samples=128)
        Image.fromarray(render_np).save(os.path.join(RENDER_DIR, f"final_az{az:+.0f}.png"))

    draw_curves(history, os.path.join(RENDER_DIR, "training_curves.png"))
    print(f"Final renders saved to {RENDER_DIR}/")


if __name__ == "__main__":
    train()
