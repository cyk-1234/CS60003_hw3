# Object A — 背景高斯点修剪 + 环绕视频渲染

本目录是一个**独立可运行的子项目**：从 `checkpoint_30000.pth` 中加载 3D Gaussian Splatting 模型，
对背景高斯点进行修剪（仅保留中心蓝白色鼠标相关的点），然后使用 LiteGS 渲染环绕（orbit）视频。

---

## 目录结构

本目录（`orbit/object_A/`）的所有路径均以本目录为基准：

```
orbit/object_A/
├── README.md              # 本文件
├── prune_and_render.py    # 主脚本 (修剪 + 渲染)
├── checkpoint_30000.pth   # 输入: 3DGS checkpoint
└── output/                # 运行时生成
    ├── frames/            # 渲染帧 (00000.png ~ 00119.png)
    ├── object_A_pruned.pth   # 修剪后的 checkpoint
    ├── object_A_pruned.ply   # 修剪后的 PLY (供可视化 / LiteGS 读取)
    └── object_A_orbit.mp4    # 最终环绕视频
```

依赖目录结构（在仓库根目录 `../../` 下）：

```
<repo root>/
├── LiteGS/              # 3D 渲染库 (import litegs)
│   └── litegs/
│       └── submodules/
│           ├── fused_ssim/        # 需 pip install -e 编译
│           ├── gaussian_raster/   # 需编译
│           └── simple-knn/        # 需编译
└── orbit/
    └── object_A/        # 本目录
```

---

## 环境要求

- **Python 3.10** (与 `LiteGS/litegs/submodules/fused_ssim/build/lib.linux-x86_64-cpython-310` 匹配)
- **GPU**: CUDA 11.8+ 可运行的 NVIDIA GPU (LiteGS 需要 CUDA)
- **ffmpeg**: 用于最后合成视频 (`ffmpeg -version`)

### 主要依赖

```
torch         >= 2.0  (带 CUDA)
numpy         >= 1.23
opencv-python >= 4.8
plyfile       >= 1.0
open3d        >= 0.17  # 可选, 仅在 LiteGS 失败时作为 fallback
litegs                 # 相对路径 <repo root>/LiteGS/
fused_ssim             # 编译后的 LiteGS 子模块
```

### 推荐安装方式

```bash
# 1) 新建/进入虚拟环境 (相对于本目录)
python -m venv ../../venv
source ../../venv/bin/activate

# 2) 安装基础依赖
pip install numpy torch opencv-python plyfile open3d

# 3) 编译 LiteGS 子模块 (关键一步)
#    工作目录在 <repo root> 下
cd ../../LiteGS/litegs/submodules/simple-knn     && pip install -e . && cd -
cd ../../LiteGS/litegs/submodules/fused_ssim     && pip install -e . && cd -
cd ../../LiteGS/litegs/submodules/gaussian_raster && pip install -e . && cd -
```

也可参考 `../../LiteGS/requirement.txt`。

---

## 运行方式

直接运行主脚本即可：

```bash
# 方式 1: 在本目录下
cd /path/to/orbit/object_A
python prune_and_render.py

# 方式 2: 从任意位置运行 (脚本会解析自身所在目录)
python /path/to/orbit/object_A/prune_and_render.py
```

运行后会打印三步进度：

```
============================================================
[1/3] 加载 checkpoint 并分析/修剪
============================================================
  原始高斯点数量: 129776
  蓝白色高亮点数: 2209
  鼠标中心: [0.309, 1.091, 0.860]
  鼠标半径: 2.000
  保留: 3943 / 129776  (3.0%)

============================================================
[2/3] 保存修剪后的模型
============================================================
  Checkpoint: ./output/object_A_pruned.pth  (3943 points)
  PLY:        ./output/object_A_pruned.ply  (3943 points)

============================================================
[3/3] 环绕视频渲染 (LiteGS)
============================================================
  已加载 3943 个高斯点
  对象半径 ≈ 3.62, 相机半径 = 15.00
  ... (每 20 帧一条进度)
  渲染完成 (≈ 1.0s)
  合成视频 ...
  视频: ./output/object_A_orbit.mp4  (≈ 0.1 MB)
============================================================
```

### 预期输出

| 文件 | 说明 |
|---|---|
| `output/object_A_pruned.pth` | 修剪后的 checkpoint (可用于其他 3DGS 流程) |
| `output/object_A_pruned.ply` | 修剪后的 PLY (可被 LiteGS / SIBR / 任何 3DGS 查看器读取) |
| `output/frames/*.png` | 120 帧渲染结果 (绕 y 轴一周) |
| `output/object_A_orbit.mp4` | 120 帧 / 30fps = 4s 环绕视频 (H.264, yuv420p) |

---

## 实现细节

脚本主要做三件事：

### 1. 定位鼠标（蓝白色区域）
- 加载所有高斯点的 (x, y, z) 以及球谐 DC 颜色。
- 过滤出**亮度高 + 蓝色偏强**的点（`brightness > 0.7, B - R > 0.05`）。
- 对这些点做 2.5 半径迭代收敛，得到"鼠标中心"。

### 2. 以小球体保留鼠标
- 以鼠标中心为球心，使用 `radius ≈ 2.0` 做几何剔除。
- 只有**球内 + opacity > 0.15** 的点被保留，其余全丢弃。

### 3. 环绕渲染
- 在 y 轴平面上以 `radius = 15.0` 均匀放置 120 个相机。
- 每个相机 `look_at = mouse_center, up = (0,1,0)`。
- 用 LiteGS `render_preprocess + render` 渲染每帧；
- 最后通过 `ffmpeg` 合成 `object_A_orbit.mp4`。

如 LiteGS 因 CUDA / 编译问题失败，脚本会自动回退到 Open3D 点云渲染 (`render_orbit_open3d`)。

---

## 常见问题

**Q: 运行时提示找不到 `litegs` 模块?**
A: 请确保 `<repo root>/LiteGS` 确实存在，并子模块 `gaussian_raster` / `fused_ssim` / `simple-knn` 已 `pip install -e` 编译。

**Q: 运行时报错 `RuntimeError: error pred_allocate_size`?**
A: 通常是 view/proj 矩阵行/列主序错误。本脚本已修复为 LiteGS 期望的列主序。

**Q: 我想调整保留半径/保留点数?**
A: 编辑 `prune_and_render.py` 顶部 `OPACITY_THRESHOLD`，或在 `load_and_prune()` 中调 `mouse_r` 逻辑。

**Q: 我想要更高分辨率 / 更多帧?**
A: 修改 `render_orbit_litegs()` 中 `W, H = 960, 720` 与 `N_FRAMES = 120` 即可。
