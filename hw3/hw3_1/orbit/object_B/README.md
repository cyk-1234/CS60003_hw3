# Object B — 高斯球点云与环绕视频生成

从 `last.ckpt`（训练好的 NeRF 风格几何网络）中**各向同性采样**表面点云，转换为
3D 高斯球（3DGS PLY 格式），并生成环绕视频。所有路径均为相对路径。

## 环境要求

- Python 3.8+
- NumPy（数组运算）
- PyTorch（加载 checkpoint + 网络推理）
- OpenCV（视频渲染）

### 安装

```bash
pip install numpy torch opencv-python
```

> 注：PyTorch 安装请根据你的 CUDA 版本选择合适的命令。CPU 版本也可运行（较慢）。
> 不需要 GPU，纯 CPU 推理即可完成。

## 文件结构

```
orbit/object_B/             # ← 工作文件夹
├── README.md               # 本文件
├── sample_and_render.py    # 主脚本（采样 + 渲染）
├── _debug.py               # 调试脚本（可选）
├── object_b.ply            # [输出] 3D 高斯球 PLY（3DGS 格式）
├── object_b_points.ply     # [输出] XYZRGB 点云 PLY
└── orbit_obj_b.mp4         # [输出] 环绕视频 960×720

../../object_B/             # ← 输入（相对路径）
└── outputs/object_B/
    └── fresh_tomato_v2@20260620-025258/
        └── ckpts/
            └── last.ckpt   # ← 训练 checkpoint（输入）
```

## 运行

```bash
cd orbit/object_B        # 进入工作目录
python sample_and_render.py
```

### 预期输出（运行日志）

```
Working dir : ./orbit/object_B
Checkpoint  : ../../object_B/outputs/object_B/fresh_tomato_v2@20260620-025258/ckpts/last.ckpt
Output PLY  : object_b.ply , object_b_points.ply
Output video: orbit_obj_b.mp4

[Step 1/4] Auto-inferring geometry network from last.ckpt ...
  (auto-detects n_freqs, hidden dims, bbox from ckpt)

[Step 2/4] Isotropic surface sampling ...
  (Fibonacci lattice 50k directions + ray marching)

[Step 3/4] Writing Gaussian-sphere PLY ...
  Saved: object_b.ply
  Saved: object_b_points.ply

[Step 4/4] Rendering orbit video ...
  (960x720, 120 frames, orbiting around the object)
  Saved: orbit_obj_b.mp4

===================== DONE =====================
```

## 采样方法：各向同性表面采样

不同于笛卡尔网格（会在对角线方向产生各向异性），本脚本使用：

1. **Fibonacci 球面格子** — 在单位球面上生成 50,000 个均匀分布的方向
2. **射线步进** — 沿每个方向从外向内评估密度，找到最外层密度壳（> 射线最大密度 30%）
3. **表面点** — 每个射线的表面位置即为一个采样点
4. **颜色** — 直接从 ckpt 的 `feature_network` 输出（sigmoid 激活）获取

### 高斯球参数

- **球半径** = `(4.0/255) × 1.5 ≈ 0.0235`（与标准 256³ 网格采样一致）
- **不透明度** = `log(0.85 / 0.15)`
- **球谐** — 仅 DC 项（3 通道颜色直接编码为 SH DC 系数）

### 视频渲染参数

- **分辨率**：960 × 720
- **帧数**：120
- **相机距离**：物体有效半径 × 4.5
- **FOV**：45°
- **渲染球半径**：step × 3.0（与网格方案一致）
- **形态学膨胀**：半径 3 像素

## 输出说明

| 文件 | 格式 | 用途 |
|------|------|------|
| `object_b.ply` | 3DGS PLY binary | 可直接导入 Gaussian Splatting 查看器 |
| `object_b_points.ply` | XYZRGB PLY binary | 快速点云预览（Meshlab / Open3D 等） |
| `orbit_obj_b.mp4` | MP4 H.264 | 环绕预览视频 |

## 注意事项

- 所有路径均为**相对路径**，以 `orbit/object_B` 为根目录
- 请确保 `../../object_B/outputs/object_B/fresh_tomato_v2@20260620-025258/ckpts/last.ckpt` 存在
- 运行时间：约 5-15 秒（取决于 CPU 性能）
- 运行前若已有同名输出文件，会被覆盖
