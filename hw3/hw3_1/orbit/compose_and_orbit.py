"""
合成场景：背景点云 + 三个物体 (A/B/C)，围绕花盆近距离环绕拍摄。
- 使用真正的高斯泼溅 (3D Gaussian Splatting) 渲染：
  - 3D 协方差矩阵 (scale + 四元数旋转) → 相机空间 → 2D 投影
  - 按深度排序后 alpha 混合 (front-to-back compositing)
  - 使用 2D 高斯核权重
- 用 (x, z) 平面绿色点密度峰值定位花盆，再通过绿色点的 y 分布与局部
  其他 y 分布对比，自动判断 y 轴方向。
- 相机使用 y-up 统一坐标系：y 越大越在上方。
"""
import os
import math
import time

import numpy as np
import cv2
from plyfile import PlyData
from numba import njit

# ---------- 常量 / 路径 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

BG_PLY = "../environment/output/point_cloud/finish/point_cloud.ply"
OBJ_A_PLY = "object_A/output/object_A_pruned.ply"
OBJ_B_PLY = "object_B/object_b.ply"
OBJ_C_PLY = "object_C/object_c.ply"

OUTPUT_DIR = "output_composed"
os.makedirs(OUTPUT_DIR, exist_ok=True)
VIDEO_PATH = os.path.join(OUTPUT_DIR, "orbit_pot.mp4")

WIDTH, HEIGHT = 1280, 800
FPS = 30
N_FRAMES = 300  # 10 秒
FOV_DEG = 50.0

# 目标物体半径 (世界单位)
TARGET_RADIUS_OBJ = 0.10  # 默认大小
TARGET_RADIUS_OBJ_A = 0.30  # 物体A 放大3倍
# 物体距花盆的水平距离
OBJ_DIST = 0.60

# 全局高斯尺度缩放因子 (减小高斯点大小，降低模糊度)
GLOBAL_SCALE_FACTOR = 0.5


# ---------- 四元数 → 旋转矩阵 ----------
def quat_to_rotmat(w, x, y, z):
    """四元数 (w, x, y, z) → 3x3 旋转矩阵 (标准 Hamilton 乘积约定)"""
    r = np.zeros((3, 3), dtype=np.float64)
    r[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    r[0, 1] = 2.0 * (x * y - w * z)
    r[0, 2] = 2.0 * (x * z + w * y)
    r[1, 0] = 2.0 * (x * y + w * z)
    r[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    r[1, 2] = 2.0 * (y * z - w * x)
    r[2, 0] = 2.0 * (x * z - w * y)
    r[2, 1] = 2.0 * (y * z + w * x)
    r[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return r


def build_cov3d(scales, quats):
    """
    从高斯尺度和四元数构建 3D 协方差矩阵。
    scales: (N, 3) - exp(scale_log) 后的世界单位 sigma
    quats:  (N, 4) - (w, x, y, z)
    返回:   (N, 3, 3) 协方差矩阵 Σ = R S S^T R^T = R diag(s²) R^T
    """
    N = len(scales)
    cov3d = np.zeros((N, 3, 3), dtype=np.float64)

    for i in range(N):
        R = quat_to_rotmat(quats[i, 0], quats[i, 1], quats[i, 2], quats[i, 3])
        S2 = np.diag(scales[i] ** 2)
        cov3d[i] = R @ S2 @ R.T

    return cov3d


# ---------- 点云读取 ----------
def load_ply_gs(path):
    """读取 PLY (3DGS 格式)，返回 xyz, rgb, scales, quats, opacity."""
    print(f"  读取 {path}")
    t0 = time.time()
    data = PlyData.read(path)
    v = data.elements[0]

    x = np.asarray(v["x"], dtype=np.float64)
    y = np.asarray(v["y"], dtype=np.float64)
    z = np.asarray(v["z"], dtype=np.float64)
    xyz = np.stack([x, y, z], axis=-1)

    SH_C0 = 0.28209479177387814
    f0 = np.asarray(v["f_dc_0"], dtype=np.float32)
    f1 = np.asarray(v["f_dc_1"], dtype=np.float32)
    f2 = np.asarray(v["f_dc_2"], dtype=np.float32)
    r = np.clip(0.5 + f0 * SH_C0, 0.0, 1.0)
    g = np.clip(0.5 + f1 * SH_C0, 0.0, 1.0)
    b = np.clip(0.5 + f2 * SH_C0, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)

    # 增强饱和度，使颜色更鲜艳
    gray = rgb.mean(axis=-1, keepdims=True)
    rgb = np.clip(gray + 1.25 * (rgb - gray), 0.0, 1.0)

    # Scales: exp(log_scale) → 世界单位 sigma
    s0 = np.asarray(v["scale_0"], dtype=np.float32)
    s1 = np.asarray(v["scale_1"], dtype=np.float32)
    s2 = np.asarray(v["scale_2"], dtype=np.float32)
    scales = np.exp(np.stack([s0, s1, s2], axis=-1)).astype(np.float64)

    # Quaternion: (w, x, y, z)
    qw = np.asarray(v["rot_0"], dtype=np.float32)
    qx = np.asarray(v["rot_1"], dtype=np.float32)
    qy = np.asarray(v["rot_2"], dtype=np.float32)
    qz = np.asarray(v["rot_3"], dtype=np.float32)
    quats = np.stack([qw, qx, qy, qz], axis=-1).astype(np.float64)

    # Opacity: logit → sigmoid
    raw_op = np.asarray(v["opacity"], dtype=np.float32)
    opacity = 1.0 / (1.0 + np.exp(-raw_op))

    print(f"    {len(xyz)} 点 ({time.time()-t0:.1f}s)")
    return xyz, rgb, scales, quats, opacity


# ---------- Numba 加速的高斯泼溅渲染 ----------
@njit
def render_gs_frame(u, v, depth, cov_a, cov_b, cov_c, cov_det, color, opacity, W, H):
    """
    真正的高斯泼溅渲染 (alpha blending, 2D 高斯核)。

    参数:
      u, v:      屏幕坐标 (N,)
      depth:     深度值 (N,), 越小越近
      cov_a,b,c: 2D 协方差矩阵 [[a,b],[b,c]] 的分量 (N,)
      cov_det:   cov2d 行列式 a*c - b*b (N,)
      color:     RGB 颜色 (N, 3), float32
      opacity:   不透明度 (N,), float32
      W, H:      图像宽高

    算法: 按深度从近到远排序, 逐高斯核在 AABB 内 alpha 混合
    """
    N = len(u)

    # 计算 3-sigma 半径
    trace = cov_a + cov_c
    disc = np.empty(N, dtype=np.float64)
    for i in range(N):
        d = trace[i] * trace[i] - 4.0 * cov_det[i]
        disc[i] = max(d, 0.0)
    lambda_max = 0.5 * (trace + np.sqrt(disc))
    radius = 3.0 * np.sqrt(lambda_max)

    # 按深度排序 (从近到远 = front-to-back)
    order = np.argsort(depth)

    # 输出缓冲: frame (H,W,3) float32
    frame = np.zeros((H, W, 3), dtype=np.float32)
    T = np.ones((H, W), dtype=np.float32)  # 透射率

    for k in range(N):
        i = order[k]
        ui = u[i]
        vi = v[i]
        ri = radius[i]

        if ri < 0.5:
            # 单像素覆盖: 简化为点写
            px = int(round(ui))
            py = int(round(vi))
            if 0 <= px < W and 0 <= py < H:
                T_p = T[py, px]
                if T_p > 0.001:
                    alpha = min(opacity[i], 0.999)
                    frame[py, px, 0] += T_p * alpha * color[i, 0]
                    frame[py, px, 1] += T_p * alpha * color[i, 1]
                    frame[py, px, 2] += T_p * alpha * color[i, 2]
                    T[py, px] *= (1.0 - alpha)
        else:
            # 多像素高斯 splat: 遍历 AABB
            u0 = max(int(np.floor(ui - ri)), 0)
            u1 = min(int(np.ceil(ui + ri)), W - 1)
            v0 = max(int(np.floor(vi - ri)), 0)
            v1 = min(int(np.ceil(vi + ri)), H - 1)

            a_i = cov_a[i]
            b_i = cov_b[i]
            c_i = cov_c[i]
            det_i = max(cov_det[i], 1e-10)
            inv_det = 1.0 / det_i

            for py in range(v0, v1 + 1):
                for px in range(u0, u1 + 1):
                    T_p = T[py, px]
                    if T_p < 0.001:
                        continue

                    du = float(px) - ui
                    dv = float(py) - vi

                    # 二次型 Q = delta^T Σ^{-1} delta
                    Q = (c_i * du * du - 2.0 * b_i * du * dv + a_i * dv * dv) * inv_det

                    if Q > 9.0:  # 3-sigma 截断
                        continue

                    G = math.exp(-0.5 * Q)
                    alpha = min(opacity[i] * G, 0.999)

                    frame[py, px, 0] += T_p * alpha * color[i, 0]
                    frame[py, px, 1] += T_p * alpha * color[i, 1]
                    frame[py, px, 2] += T_p * alpha * color[i, 2]
                    T[py, px] *= (1.0 - alpha)

    return frame


# ---------- 主流程 ----------
def main():
    print("=" * 60)
    print("[1/4] 读取点云 (含 3DGS 参数)")
    print("=" * 60)
    bg_xyz, bg_rgb, bg_scales, bg_quats, bg_opacity = load_ply_gs(BG_PLY)
    a_xyz, a_rgb, a_scales, a_quats, a_opacity = load_ply_gs(OBJ_A_PLY)
    b_xyz, b_rgb, b_scales, b_quats, b_opacity = load_ply_gs(OBJ_B_PLY)
    c_xyz, c_rgb, c_scales, c_quats, c_opacity = load_ply_gs(OBJ_C_PLY)

    # 构建 3D 协方差矩阵
    print("  构建 3D 协方差矩阵...")
    t_cov = time.time()
    bg_cov3d = build_cov3d(bg_scales, bg_quats)
    a_cov3d = build_cov3d(a_scales, a_quats)
    b_cov3d = build_cov3d(b_scales, b_quats)
    c_cov3d = build_cov3d(c_scales, c_quats)
    print(f"  完成 ({time.time()-t_cov:.1f}s)")

    print()
    print("=" * 60)
    print("[2/4] 自动判定 y 轴方向，定位花盆")
    print("=" * 60)

    # 绿色植物点
    is_green = (bg_rgb[:, 1] > bg_rgb[:, 0] + 0.03) & \
               (bg_rgb[:, 1] > bg_rgb[:, 2] + 0.03) & \
               (bg_rgb[:, 1] > 0.25)

    q1, q99 = np.percentile(bg_xyz[:, 0], [1, 99])
    qy1, qy99 = np.percentile(bg_xyz[:, 1], [1, 99])
    qz1, qz99 = np.percentile(bg_xyz[:, 2], [1, 99])
    core_mask = (bg_xyz[:, 0] > q1) & (bg_xyz[:, 0] < q99) & \
                (bg_xyz[:, 1] > qy1) & (bg_xyz[:, 1] < qy99) & \
                (bg_xyz[:, 2] > qz1) & (bg_xyz[:, 2] < qz99)
    print(f"  核心点数: {core_mask.sum()}/{len(bg_xyz)}")

    core_xyz = bg_xyz[core_mask]

    # 绿色点在 (x,z) 的密度峰值 → 花盆水平坐标
    is_green_core = is_green[core_mask]
    if is_green_core.sum() < 1000:
        raise RuntimeError("未能在背景中找到绿色点")
    gx = core_xyz[is_green_core, 0]
    gz = core_xyz[is_green_core, 2]
    H_hist, xe, ze = np.histogram2d(gx, gz, bins=40)
    mi = np.unravel_index(int(H_hist.argmax()), H_hist.shape)
    pot_x = float((xe[mi[0]] + xe[mi[0] + 1]) / 2.0)
    pot_z = float((ze[mi[1]] + ze[mi[1] + 1]) / 2.0)
    print(f"  花盆 (x,z) = ({pot_x:.2f}, {pot_z:.2f})")

    # 局部 y 分布分析
    local_mask = (np.abs(core_xyz[:, 0] - pot_x) < 0.8) & \
                 (np.abs(core_xyz[:, 2] - pot_z) < 0.8)
    yloc_green = core_xyz[is_green_core & local_mask, 1]
    yloc_nongreen = core_xyz[~is_green_core & local_mask, 1]

    print(f"  花盆附近点数: green={len(yloc_green)}/nongreen={len(yloc_nongreen)}")

    gy10 = float(np.percentile(yloc_green, 10)) if len(yloc_green) > 100 else 0
    ngy50 = float(np.percentile(yloc_nongreen, 50)) if len(yloc_nongreen) > 100 else 0
    print(f"  绿色点 y 10%: {gy10:.2f}, 非绿色点 y 50%: {ngy50:.2f}")

    # 判断 y 方向
    if gy10 < ngy50:
        print("  [判定] y 越小越上方 (y-down) → 翻转 y 为 y-up")
        y_is_down = True
        pot_y_raw = gy10
        ground_y_raw = ngy50
    else:
        print("  [判定] y 越大越上方 (y-up)")
        y_is_down = False
        pot_y_raw = gy10
        ground_y_raw = ngy50

    pot_center_raw = np.array([pot_x, pot_y_raw, pot_z], dtype=np.float64)

    # 统一 y-up 坐标系
    if y_is_down:
        bg_xyz[:, 1] = -bg_xyz[:, 1]
        a_xyz[:, 1] = -a_xyz[:, 1]
        b_xyz[:, 1] = -b_xyz[:, 1]
        c_xyz[:, 1] = -c_xyz[:, 1]

        # 对协方差矩阵应用 y-反射: Σ' = diag(1,-1,1) Σ diag(1,-1,1)
        # 即翻转包含 y 的 off-diagonal 元素
        bg_cov3d[:, 0, 1] *= -1; bg_cov3d[:, 1, 0] *= -1
        bg_cov3d[:, 1, 2] *= -1; bg_cov3d[:, 2, 1] *= -1
        a_cov3d[:, 0, 1] *= -1; a_cov3d[:, 1, 0] *= -1
        a_cov3d[:, 1, 2] *= -1; a_cov3d[:, 2, 1] *= -1
        b_cov3d[:, 0, 1] *= -1; b_cov3d[:, 1, 0] *= -1
        b_cov3d[:, 1, 2] *= -1; b_cov3d[:, 2, 1] *= -1
        c_cov3d[:, 0, 1] *= -1; c_cov3d[:, 1, 0] *= -1
        c_cov3d[:, 1, 2] *= -1; c_cov3d[:, 2, 1] *= -1

        pot_center = np.array([pot_x, -pot_y_raw, pot_z], dtype=np.float64)
        ground_y = -ground_y_raw
    else:
        pot_center = pot_center_raw.copy()
        ground_y = ground_y_raw

    print(f"  花盆中心 (y-up): ({pot_center[0]:.2f}, {pot_center[1]:.2f}, {pot_center[2]:.2f})")
    print(f"  桌面 y: {ground_y:.2f}")

    # 密度峰值重定位花盆中心高度
    local_broad = (np.abs(bg_xyz[:, 0] - pot_center[0]) < 1.5) & \
                  (np.abs(bg_xyz[:, 2] - pot_center[2]) < 1.5)
    local_broad_y = bg_xyz[local_broad, 1]
    H_yb, y_edges_b = np.histogram(local_broad_y, bins=30)
    pot_y_peak = float((y_edges_b[H_yb.argmax()] + y_edges_b[H_yb.argmax() + 1]) / 2.0)
    pot_center[1] = pot_y_peak
    print(f"  花盆中心 (密度峰值): ({pot_center[0]:.2f}, {pot_center[1]:.2f}, {pot_center[2]:.2f})")

    # 拟合地面平面获取 up 向量
    ground_mask = (np.abs(bg_xyz[:, 1] - ground_y) < 0.3) & \
                  (np.abs(bg_xyz[:, 0] - pot_center[0]) < 5.0) & \
                  (np.abs(bg_xyz[:, 2] - pot_center[2]) < 5.0)
    ground_pts = bg_xyz[ground_mask]
    print(f"  地面拟合点数: {len(ground_pts)}")
    if len(ground_pts) > 100:
        if len(ground_pts) > 5000:
            rng = np.random.default_rng(42)
            ground_pts = ground_pts[rng.choice(len(ground_pts), 5000, replace=False)]
        centroid = ground_pts.mean(axis=0)
        _, _, vh = np.linalg.svd(ground_pts - centroid)
        ground_normal = vh[2]
        if ground_normal[1] < 0:
            ground_normal = -ground_normal
        ground_normal = ground_normal / np.linalg.norm(ground_normal)
        print(f"  地面法线: ({ground_normal[0]:.4f}, {ground_normal[1]:.4f}, {ground_normal[2]:.4f})")
        # 强制使用标准 y-up，确保轨道完全水平无歪斜
        orbit_up = np.array([0.0, 1.0, 0.0])
    else:
        orbit_up = np.array([0.0, 1.0, 0.0])
        print(f"  地面点数不足，使用标准 y-up")

    # ---------- 放置物体 ----------
    print()
    print("=" * 60)
    print("[3/4] 物体归一化并放置到花盆周围")
    print("=" * 60)

    def place_object_gs(xyz, rgb, scales, quats, opacity, cov3d, pos, target_rad, max_scale_factor=0.2):
        """
        放置物体: 归一化大小 + 定位 + 缩放协方差。
        scales: (N, 3) sigma per axis
        cov3d:  (N, 3, 3) 会被就地修改
        """
        center = xyz.mean(axis=0)
        xc = xyz - center
        r = float(np.percentile(np.linalg.norm(xc, axis=1), 95))
        s = target_rad / max(r, 1e-6)

        # 缩放位置
        x_new = xc * s
        y_min = float(x_new[:, 1].min())
        x_new[:, 1] -= y_min
        x_new = x_new + np.asarray(pos, dtype=np.float64).reshape(1, 3)

        # 缩放高斯尺度和协方差
        scale_factor = min(s, max_scale_factor)
        scales_new = scales * scale_factor
        cov3d_new = cov3d * (scale_factor * scale_factor)
        quats_new = quats.copy()

        return x_new.astype(np.float64), rgb, scales_new, quats_new, opacity, cov3d_new

    # 在花盆周围均匀分布 3 个物体
    ang_step = 2.0 * math.pi / 3.0
    dist = OBJ_DIST
    positions = []
    for i in range(3):
        ang = ang_step * i
        pos = np.array([
            pot_center[0] + dist * math.cos(ang),
            ground_y,
            pot_center[2] + dist * math.sin(ang),
        ], dtype=np.float64)
        positions.append(pos)
        print(f"  物体 {i+1}: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")

    a_xyz2, a_rgb2, a_scales2, a_quats2, a_opacity2, a_cov3d2 = \
        place_object_gs(a_xyz, a_rgb, a_scales, a_quats, a_opacity, a_cov3d,
                        positions[0], TARGET_RADIUS_OBJ_A)
    b_xyz2, b_rgb2, b_scales2, b_quats2, b_opacity2, b_cov3d2 = \
        place_object_gs(b_xyz, b_rgb, b_scales, b_quats, b_opacity, b_cov3d,
                        positions[1], TARGET_RADIUS_OBJ)
    c_xyz2, c_rgb2, c_scales2, c_quats2, c_opacity2, c_cov3d2 = \
        place_object_gs(c_xyz, c_rgb, c_scales, c_quats, c_opacity, c_cov3d,
                        positions[2], TARGET_RADIUS_OBJ)

    obj_centers = np.array([
        a_xyz2.mean(axis=0),
        b_xyz2.mean(axis=0),
        c_xyz2.mean(axis=0),
    ], dtype=np.float64)
    obj_radii = [
        float(np.percentile(np.linalg.norm(a_xyz2 - obj_centers[0], axis=1), 95)),
        float(np.percentile(np.linalg.norm(b_xyz2 - obj_centers[1], axis=1), 95)),
        float(np.percentile(np.linalg.norm(c_xyz2 - obj_centers[2], axis=1), 95)),
    ]
    print(f"  A/B/C 点数: {len(a_xyz2)} / {len(b_xyz2)} / {len(c_xyz2)}")

    # ---------- 合并所有高斯 ----------
    print()
    print("=" * 60)
    print("[4/4] 高斯泼溅渲染环绕视频 (3DGS alpha blending)")
    print("=" * 60)

    all_xyz = np.concatenate([bg_xyz, a_xyz2, b_xyz2, c_xyz2], axis=0)
    all_rgb = np.concatenate([bg_rgb, a_rgb2, b_rgb2, c_rgb2], axis=0).astype(np.float32)
    all_opacity = np.concatenate([bg_opacity, a_opacity2, b_opacity2, c_opacity2], axis=0).astype(np.float32)
    all_cov3d = np.concatenate([bg_cov3d, a_cov3d2, b_cov3d2, c_cov3d2], axis=0)

    # 应用全局缩放因子到 3D 协方差，减小高斯点大小
    all_cov3d *= (GLOBAL_SCALE_FACTOR ** 2)

    focal = 0.5 * WIDTH / math.tan(math.radians(FOV_DEG) / 2.0)
    cx_im, cy_im = WIDTH / 2.0, HEIGHT / 2.0

    orbit_radius = 8.0  # 拉远摄影距离，减小模糊度
    orbit_target = pot_center.copy()
    orbit_height = 0.0

    # 渲染帧到临时目录，最后合成视频以保证流畅播放
    frames_dir = os.path.join(OUTPUT_DIR, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    obj_colors = [(0, 200, 255), (255, 100, 100), (200, 100, 255)]
    obj_labels = ["A", "B", "C"]

    t_start = time.time()
    for fi in range(N_FRAMES):
        t_frame = time.time()

        ang = 2.0 * math.pi * fi / N_FRAMES
        # 纯水平 xz 平面环绕
        cam_pos = np.array([
            orbit_target[0] + orbit_radius * math.cos(ang),
            orbit_target[1] + orbit_height,
            orbit_target[2] + orbit_radius * math.sin(ang),
        ], dtype=np.float64)

        # 相机坐标系
        forward = orbit_target - cam_pos
        forward /= np.linalg.norm(forward) + 1e-9
        right = np.cross(forward, orbit_up)
        right /= np.linalg.norm(right) + 1e-9
        cup = np.cross(right, forward)

        # world → camera 旋转矩阵 (3×3)
        W_rot = np.stack([right, cup, forward], axis=0)

        # 相机空间坐标
        rel = all_xyz - cam_pos.reshape(1, 3)
        cam_x = rel @ right
        cam_y = rel @ cup
        cam_z = rel @ forward

        # 过滤可见点 (前方 + 画面内)
        visible = cam_z > 0.05
        inv_z = 1.0 / cam_z[visible]
        u = cx_im + focal * cam_x[visible] * inv_z
        v = cy_im - focal * cam_y[visible] * inv_z

        in_frame = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
        idx_vis = np.where(visible)[0][in_frame]

        u_vis = u[in_frame].astype(np.float64)
        v_vis = v[in_frame].astype(np.float64)
        d_vis = cam_z[visible][in_frame]
        col_vis = all_rgb[idx_vis]
        op_vis = all_opacity[idx_vis]
        cov3d_vis = all_cov3d[idx_vis]
        inv_z_vis = inv_z[in_frame]

        N_vis = len(idx_vis)

        # 计算相机空间 2×2 协方差
        w0 = W_rot[0]; w1 = W_rot[1]
        cov00 = np.einsum('i,nij,j->n', w0, cov3d_vis, w0)
        cov01 = np.einsum('i,nij,j->n', w0, cov3d_vis, w1)
        cov11 = np.einsum('i,nij,j->n', w1, cov3d_vis, w1)

        scale2d = (focal * inv_z_vis) ** 2
        cov_a = cov00 * scale2d
        cov_b = cov01 * scale2d
        cov_c = cov11 * scale2d
        cov_det = cov_a * cov_c - cov_b * cov_b

        # 调用 numba 加速的 GS 渲染器
        frame_float = render_gs_frame(
            u_vis, v_vis, d_vis,
            cov_a, cov_b, cov_c, cov_det,
            col_vis.astype(np.float32), op_vis.astype(np.float32),
            WIDTH, HEIGHT
        )

        # 转 BGR uint8
        frame = (np.clip(frame_float, 0.0, 1.0) * 255.0).astype(np.uint8)
        frame = frame[:, :, ::-1].copy()

        # 画物体标注
        for oc, rad, col_int, lab in zip(obj_centers, obj_radii, obj_colors, obj_labels):
            rl = oc - cam_pos
            zc = rl @ forward
            if zc <= 0.05:
                continue
            xc_ = rl @ right; yc_ = rl @ cup
            su = int(cx_im + focal * xc_ / zc)
            sv = int(cy_im - focal * yc_ / zc)
            if not (-50 <= su < WIDTH + 50 and -50 <= sv < HEIGHT + 50):
                continue
            sr = int(max(20, focal * rad * 2.0 / zc))
            cv2.circle(frame, (su, sv), sr, col_int, 2, cv2.LINE_AA)
            cv2.putText(frame, lab, (su + sr + 6, sv - sr),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, col_int, 2, cv2.LINE_AA)

        cv2.putText(frame, "3D Gaussian Splatting - Orbit around the potted plant",
                    (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"frame {fi+1:04d}/{N_FRAMES} | visible {N_vis} Gaussians",
                    (20, HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

        # 保存帧为 PNG
        frame_path = os.path.join(frames_dir, f"frame_{fi+1:04d}.png")
        cv2.imwrite(frame_path, frame)

        t_elapsed = time.time() - t_frame
        if (fi + 1) % 10 == 0 or fi == 0:
            elapsed_total = time.time() - t_start
            print(f"  frame {fi+1:04d}/{N_FRAMES} | {N_vis} Gaussians | "
                  f"per-frame {t_elapsed:.1f}s | total {elapsed_total:.1f}s", flush=True)

    print(f"\n  帧渲染完成 ({time.time()-t_start:.1f}s)，正在合成视频...")

    # 从帧序列合成流畅视频
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_PATH, fourcc, FPS, (WIDTH, HEIGHT))
    for fi in range(N_FRAMES):
        frame_path = os.path.join(frames_dir, f"frame_{fi+1:04d}.png")
        frame = cv2.imread(frame_path)
        writer.write(frame)
    writer.release()

    # 清理临时帧文件
    import shutil
    shutil.rmtree(frames_dir)
    print(f"  临时帧已清理")

    total = time.time() - t_start
    print(f"  总耗时: {total:.1f}s ({total/60:.1f} min)")
    print(f"  视频: {VIDEO_PATH} ({os.path.getsize(VIDEO_PATH)/1024/1024:.1f} MB)")

    print()
    print("=" * 60)
    print("完成 - 3D Gaussian Splatting 渲染")
    print("=" * 60)
    print(f"  分辨率: {WIDTH}x{HEIGHT}, 帧数: {N_FRAMES}, FPS: {FPS}")
    print(f"  总高斯点数: {len(all_xyz)}")
    print(f"  渲染方式: 真正高斯泼溅 (2D 高斯核 + alpha 混合)")
    print(f"  视频文件: {VIDEO_PATH}")


if __name__ == "__main__":
    main()
