# 题目一：场景融合与环绕渲染

将三个 AIGC/真实重建的 3DGS PLY 物体合成到背景场景中，使用**真正的高斯泼溅**（3D 协方差投影 + 2D 高斯核 + front-to-back alpha 混合）渲染 10 秒环绕视频。

## 渲染原理

- **3D 协方差矩阵**：从 PLY 中的 `scale_0-2`（各向异性尺度）和 `rot_0-3`（四元数旋转）构建 Σ₃D = R·diag(s²)·Rᵀ
- **2D 投影**：相机空间旋转后再透视投影，Σ₂D = (focal/z)² · (W·Σ₃D·Wᵀ)[:2,:2]
- **Alpha 混合**：按深度从近到远排序，逐高斯核遍历其屏幕 AABB 内像素，使用 front-to-back alpha compositing：
  ```
  C_pixel = Σ Tᵢ · αᵢ · cᵢ
  Tᵢ₊₁ = Tᵢ · (1 - αᵢ)
  αᵢ = opacityᵢ · exp(-½ · δᵀ · Σ₂D⁻¹ · δ)
  ```
- 使用 Numba JIT 加速逐像素渲染循环

## 安装环境

```bash
# Python 3.10+
pip install numpy opencv-python plyfile numba
```

## 文件结构

```
orbit/
├── compose_and_orbit.py          # 主脚本：场景分析 + 物体放置 + 3DGS 渲染
├── object_A/
│   └── output/
│       └── object_A_pruned.ply   # 物体 A 的 3DGS PLY（3,943 个高斯点）
├── object_B/
│   └── object_b.ply              # 物体 B 的 3DGS PLY（NeRF 表面采样 ~50k 点）
├── object_C/
│   └── object_c.ply              # 物体 C 的 3DGS PLY（NeRF 表面采样 ~50k 点）
├── output_composed/
│   └── orbit_pot.mp4             # 输出视频（1280×800, 30 FPS, 10 秒）
└── README.md
../environment/output/point_cloud/finish/
    └── point_cloud.ply           # 背景场景 3DGS PLY（2,990,930 个高斯点）
```

## 运行

```bash
cd orbit
python compose_and_orbit.py
```

### 可调整参数

编辑 `compose_and_orbit.py` 中的常量：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `WIDTH`, `HEIGHT` | 1280, 800 | 输出分辨率 |
| `N_FRAMES` | 300 | 总帧数（10 秒 @ 30 FPS） |
| `FPS` | 30 | 帧率 |
| `FOV_DEG` | 50.0 | 视场角（度） |
| `TARGET_RADIUS_OBJ` | 0.10 | 物体 B/C 目标半径（世界单位） |
| `TARGET_RADIUS_OBJ_A` | 0.30 | 物体 A 目标半径（3 倍） |
| `OBJ_DIST` | 0.60 | 物体距花盆的水平距离 |
| `GLOBAL_SCALE_FACTOR` | 0.5 | 全局高斯缩放（减小模糊，越小越清晰） |
| `orbit_radius` | 8.0 | 相机轨道半径（世界单位） |

## 前置依赖

需确保以下 PLY 文件存在（3DGS 格式，包含 `x, y, z, f_dc_0-2, opacity, scale_0-2, rot_0-3` 字段）：

- `../environment/output/point_cloud/finish/point_cloud.ply` — 背景场景
- `object_A/output/object_A_pruned.ply` — 物体 A
- `object_B/object_b.ply` — 物体 B
- `object_C/object_c.ply` — 物体 C

> **注意**：物体 B/C 的 PLY 需先通过 `nerf_to_gs.py` 从 NeRF checkpoint 采样生成。参见 `env_report/section_3d_assets.tex` 第 4 节。

## 输出

- 视频路径：`output_composed/orbit_pot.mp4`
- 分辨率：1280×800，帧率 30 FPS，10 秒环绕动画
- 总高斯点数：约 3,085,837（全量，未降采样）
- 渲染耗时：约 12–15 分钟（取决于硬件）
