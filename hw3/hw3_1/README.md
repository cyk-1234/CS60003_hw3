# 题目一：基于 3DGS 与 AIGC 的多源资产生成与真实场景融合

> HW3 深度学习与空间智能 · 期末作业

本仓库完成一条从「3D 资产生成 → 场景重建 → 资产转化 → 场景融合 → 环绕渲染」的端到端 3D 视觉链路。

## 前置准备

以下资源需自行准备（因体积过大未包含在仓库中）：

| 资源 | 大小 | 获取方式 | 放置路径 |
|------|------|----------|----------|
| stable_zero123.ckpt | ~8.6 GB | `huggingface-cli download cvlab/zero123-weights` | `object_C/load/zero123/stable_zero123.ckpt` |
| Stable Diffusion 2.1 | ~5 GB | Hugging Face 自动下载（首次运行时） | 缓存目录 |
| Mip-NeRF 360 bonsai 场景 | ~4 GB | [官方下载](https://jonbarron.info/mipnerf360/) | `../360_v2/bonsai/` |
| 物体 A 环绕视频 | ~50 MB | 用户自行拍摄 | `object_A/object_A.mp4` |
| 物体 C 单张照片 | ~1 MB | 用户自行拍摄 | `object_C/object_C.jpg` |

> **注意**：本仓库不包含任何 `.ply` (点云)、`.pth`/`.ckpt` (模型权重)、`.mp4` (视频) 文件。这些均需通过运行对应脚本生成或自行获取。

## 项目概览

| 阶段 | 目录 | 技术栈 | 说明 |
|------|------|--------|------|
| 3D 资产准备 | `object_A/` | 3DGS (gsplat) | 真实多视角重建 |
| 3D 资产准备 | `object_B/` | DreamFusion + threestudio | 文本到 3D 生成 |
| 3D 资产准备 | `object_C/` | Zero123 + NeRF | 单图到 3D 生成 |
| 场景重建 | `environment/` | LiteGS | bonsai 场景 3DGS 重建 |
| 场景重建 | `bonsai/` | 原生 3DGS | bonsai 场景对比实验 |
| 资产转化 | `orbit/object_A/` | 3DGS Pruning | 去背景 + 提取前景高斯点 |
| 资产转化 | `orbit/object_B/` | NeRF → 3DGS | DreamFusion 密度场采样 → PLY |
| 资产转化 | `orbit/object_C/` | NeRF → 3DGS | Zero123 NeRF 密度场采样 → PLY |
| 场景融合 | `orbit/` | 自建 3DGS 渲染器 | 场景分析 + 物体放置 + 高斯泼溅渲染 |

## 环境要求

- **操作系统**: Linux (Ubuntu)
- **Python**: 3.10+
- **CUDA**: 12.8
- **GPU**: NVIDIA GPU (推荐 RTX 5070 Ti / 16GB+ VRAM)
- **COLMAP**: 3.8+ (物体 A SfM)

### 创建虚拟环境

```bash
python3.10 -m venv venv
source venv/bin/activate
```

### 基础依赖

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy opencv-python plyfile matplotlib tqdm
pip install omegaconf pillow imageio rich
```

## 文件结构

```
hw3_1/
├── README.md                         # 本文件
│
├── object_A/                         # 阶段 1a: 物体 A — 多视角 3DGS 重建
│   ├── README.md
│   ├── extract_frames.py             # 视频帧提取
│   ├── run_colmap.py                 # COLMAP SfM
│   ├── train_3dgs.py                 # 3DGS 训练
│   ├── run_all.sh                    # 一键运行
│   ├── frames/                       # [生成] 提取的帧
│   ├── colmap_output/                # [生成] COLMAP 位姿
│   └── gs_output/                    # [生成] 训练 checkpoint
│
├── object_B/                         # 阶段 1b: 物体 B — 文本到 3D DreamFusion
│   ├── README.md
│   ├── object_B.yaml                 # 训练配置
│   └── threestudio/                  # threestudio 框架
│       ├── launch.py
│       └── threestudio/
│
├── object_C/                         # 阶段 1c: 物体 C — 单图到 3D Zero123+NeRF
│   ├── README.md
│   ├── train_zero123_nerf.py         # 完整流程
│   └── retrain_nerf.py               # NeRF 训练
│
├── environment/                      # 阶段 2a: 背景场景重建 (LiteGS)
│   ├── README.md
│   ├── train.py                      # 训练脚本
│   ├── eval.py                       # 评估脚本
│   ├── requirement.txt
│   └── litegs/                       # LiteGS 核心库 (含 CUDA 子模块源码)
│
├── bonsai/                           # 阶段 2b: 背景场景重建 (原生 3DGS)
│   ├── README.md
│   ├── train.py
│   ├── eval.py
│   ├── render.py
│   ├── environment.yml
│   └── submodules/                   # CUDA 子模块 (需本地编译)
│
└── orbit/                            # 阶段 3+4: 资产转化 + 场景融合与渲染
    ├── README.md
    ├── compose_and_orbit.py          # 主脚本: 场景分析 + 放置 + 3DGS 渲染
    ├── object_A/
    │   ├── readme.md
    │   └── prune_and_render.py       # 去背景脚本
    ├── object_B/
    │   ├── README.md
    │   └── sample_and_render.py      # NeRF → 3DGS 脚本
    └── object_C/
        ├── README.md
        └── sample_and_render.py      # NeRF → 3DGS 脚本


```

## 运行命令

### 阶段 1: 3D 资产准备

```bash
# 物体 A: 多视角 3DGS 重建
cd object_A
# 确保 object_A.mp4 存在于当前目录
bash run_all.sh

# 物体 B: DreamFusion 文本到 3D
cd object_B
python threestudio/launch.py --config object_B.yaml --train --gpu 0

# 物体 C: Zero123 + NeRF 单图到 3D
cd object_C
# 确保 object_C.jpg 和 load/zero123/stable_zero123.ckpt 已就位
python train_zero123_nerf.py
```

### 阶段 1.5: 编译 CUDA 子模块

```bash
# LiteGS 子模块 (environment/)
cd environment/litegs/submodules
pip install -e ./gaussian_raster
pip install -e ./simple-knn
pip install -e ./fused_ssim
```

### 阶段 2: 背景场景重建

```bash
# LiteGS (最终融合使用)
cd environment
python train.py

# 原生 3DGS (对比实验)
cd bonsai
# 先编译 CUDA 子模块
cd submodules/diff-gaussian-rasterization && pip install -e . && cd ../..
cd submodules/simple-knn && pip install -e . && cd ../..
cd submodules/fused-ssim && pip install -e . && cd ../..
# 训练
python train.py -s ../360_v2/bonsai -m ./output --eval --resolution 2 --iterations 100000
```

### 阶段 3: 资产转化 (NeRF → 3DGS PLY)

```bash
# 物体 A: 去背景 + 提取前景高斯点
cd orbit/object_A
# 将 object_A/gs_output/checkpoint_30000.pth 复制到本目录
cp ../../object_A/gs_output/checkpoint_30000.pth .
python prune_and_render.py

# 物体 B: DreamFusion NeRF → 3DGS PLY
cd orbit/object_B
# 将 object_B/outputs/.../last.ckpt 路径更新到 sample_and_render.py 中
python sample_and_render.py

# 物体 C: Zero123 NeRF → 3DGS PLY
cd orbit/object_C
python sample_and_render.py
```

### 阶段 4: 场景融合与渲染

```bash
cd orbit
pip install numba
python compose_and_orbit.py
```

输出视频: `orbit/output_composed/orbit_pot.mp4` (1280×800, 30 FPS, 10 秒)

## 技术亮点

- **多源资产生成**: 三种互补技术路径覆盖不同输入条件（视频/文本/单图）
- **3DGS 显式表示**: 利用高斯椭球体的可编辑性进行去背景、缩放、重定位
- **隐式到显式转换**: NeRF 表面采样 + 各向同性高斯球封装实现格式统一
- **真实高斯泼溅渲染**: 从零实现 3D 协方差投影 + alpha 混合管线 (Numba JIT)
- **场景自动分析**: 颜色掩膜定位花盆 + SVD 拟合地面 + 自动 y 轴方向判定
- **无降采样融合**: 全部 ~308 万高斯点参与渲染，保留完整视觉质量


## 参考

- 3D Gaussian Splatting: [https://github.com/graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- LiteGS: [https://github.com/mo-saeed/LiteGS](https://github.com/mo-saeed/LiteGS)
- DreamFusion / threestudio: [https://github.com/threestudio-project/threestudio](https://github.com/threestudio-project/threestudio)
- Zero123: [https://zero123.cs.columbia.edu](https://zero123.cs.columbia.edu)
