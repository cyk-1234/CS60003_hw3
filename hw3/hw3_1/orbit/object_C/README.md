# Object C — 高斯球点云与环绕视频生成（黑色背景）

从 TinyNeRF 训练好的 `best_nerf.pth` 中进行**体积渲染权重采样**（volume-render weight
sampling）提取表面点云，转换为 3D 高斯球（3DGS PLY 格式），并生成**黑色背景**的
环绕视频。所有路径均为相对路径。

## 环境要求

- Python 3.8+
- NumPy（数组运算）
- PyTorch（加载 checkpoint + 网络推理）
- OpenCV（视频渲染）

### 安装

```bash
pip install numpy torch opencv-python
```

> 注：PyTorch 根据你的 CUDA 版本选择合适的安装命令。**纯 CPU 推理即可完成**
> （全程约 20-40 秒，取决于 CPU 性能）。

## 文件结构

```
orbit/object_C/             # ← 工作文件夹
├── README.md               # 本文件
├── sample_and_render.py    # 主脚本（采样 + 渲染）
├── object_c.ply            # [输出] 3D 高斯球 PLY（3DGS 格式，Binary）
├── object_c_points.ply     # [输出] XYZRGB 点云 PLY（Binary）
└── orbit_obj_c.mp4         # [输出] 环绕视频（960×720，黑色背景）

../../object_C/             # ← 输入（相对路径）
└── outputs/object_C/
    └── best_nerf.pth       # ← 训练 checkpoint（输入）
```

## 运行

```bash
cd orbit/object_C          # 进入工作目录
python sample_and_render.py
```

### 预期输出（运行日志）

```
Working dir : orbit/object_C
Checkpoint  : ../../object_C/outputs/object_C/best_nerf.pth
Output PLY  : object_c.ply , object_c_points.ply
Output video: orbit_obj_c.mp4

[Step 1/4] Building TinyNeRF and loading weights ...
  Model ready.

[Step 2/4] Volume-render weight sampling for surface points ...
  Coarse 64^3 scan: peak density 82.46, center [...]
  vw-sample 500/50000 ...
  ...
  Surface points (volume-weighted): 50000/50000 (100.0%)
  Color mapping: raw_color/50.78 -> sigmoid (median mag=43.2)

[Step 3/4] Writing PLY files (50000 points) ...
  Saved: object_c.ply
  Saved: object_c_points.ply

[Step 4/4] Rendering orbit video (Y-axis orbit, 120 frames, BLACK bg) ...
  ...
  Saved: orbit_obj_c.mp4

===================== DONE =====================
Outputs:
  - Gaussian spheres PLY : object_c.ply
  - Point cloud PLY      : object_c_points.ply
  - Orbit video          : orbit_obj_c.mp4
```

## 采样方法：体积渲染权重采样

1. **64³ 粗扫描** — 在 `[-1.5, 1.5]³` 内计算密度场，取密度加权中心为
   物体参考原点
2. **Fibonacci 球面格子** — 在单位球面上生成 50,000 个均匀分布的方向
3. **射线步进** — 沿每个方向从中心向外步进 120 步（范围 0.01–3.0），
   在每个点上同时评估网络的 `density` 与 `raw_color`
4. **体积渲染权重** — 对每条射线计算 `α = 1 - exp(-σ·Δt)`，
   `T = cumprod(1-α)`，`weights = α·T`，取加权半径位置作为**表面点**，
   加权颜色作为该点的 `raw_color`
5. **颜色映射** — 用 `sigmoid(raw_color / scale)` 将大的 raw_color 正值
   映射至可接受的灰度范围（~0.52–0.99），其中 `scale = median_mag / 0.85`

### 高斯球参数（3DGS PLY）

- **球半径** = 最近邻距离中位数 × 1.5（约 0.016）
- **不透明度** = `log(0.85 / 0.15)`
- **球谐** — 仅 DC 项（3 通道颜色直接编码为 SH DC 系数）
- **缩放** — 各向同性（三轴相同）
- **旋转** — 单位四元数（无旋转）

### 视频渲染参数

- **背景颜色**：**黑色** (RGB `[0, 0, 0]`)
- **分辨率**：960 × 720
- **帧数**：120（绕 Y 轴）
- **FOV**：45°
- **渲染球半径**：3 像素
- **形态学膨胀**：圆形核，半径 3 像素（连接相邻表面点、避免点状稀疏）
- **相机距离**：物体有效半径 × `focal / (0.7 × min(W,H))`

## 输出说明

| 文件 | 格式 | 用途 |
|------|------|------|
| `object_c.ply` | 3DGS PLY (binary little-endian) | 可直接导入 Gaussian Splatting 查看器（如 SIBR、NeRF Studio viewer） |
| `object_c_points.ply` | XYZRGB PLY (uchar colors) | 快速点云预览（Meshlab / Open3D / CloudCompare 等） |
| `orbit_obj_c.mp4` | MP4 (mp4v / H.264) | 环绕预览视频（黑色背景） |

## 注意事项

- 所有路径均为**相对路径**，以 `orbit/object_C` 为根目录
- 请确保 `../../object_C/outputs/object_C/best_nerf.pth` 存在
- 运行前若已有同名输出文件，会被**覆盖**
- `torch.load(..., weights_only=False)` 用于兼容老式 state_dict
- 无需 GPU — 脚本全程使用 CPU 推理
