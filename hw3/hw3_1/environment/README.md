# HW3 任务一：场景重建 —— 基于 LiteGS 的 Bonsai 场景 3DGS 重建

## 项目概述

本项目使用 **LiteGS** (3D Gaussian Splatting 高性能实现) 对 Mip-NeRF 360 数据集中的 **bonsai** 场景进行三维重建与渲染。
训练过程通过 **SwanLab** 实时记录 loss、PSNR、高斯球数量等指标。

- **算法**: LiteGS — 3DGS 高性能实现 (≈4.7x 加速, ≈30% 显存节省)
- **场景**: bonsai (Mip-NeRF 360 室外场景)
- **输入数据**: COLMAP 稀疏重建结果 (`sparse/0`) + 多视角图像 (`images`)
- **实验追踪**: SwanLab

## 快速复刻

### 你需要准备的文件

上传或下载后, 确保以下目录结构存在:

```
hw3_1/
├── 360_v2/bonsai/                     # 数据 (需自行准备)
│   ├── images/                        # 图像 (292 张)
│   └── sparse/0/                      # COLMAP 稀疏重建
│       ├── cameras.bin
│       ├── images.bin
│       └── points3D.bin
└── environment/                       # 本项目代码
    ├── litegs/                        # LiteGS 框架 (见下)
    ├── train.py                       # 训练脚本
    ├── eval.py                        # 评估脚本
    └── README.md                      # 本文件
```

### 步骤 1: 创建虚拟环境

```bash
python3.10 -m venv venv
source venv/bin/activate
```

### 步骤 2: 克隆 LiteGS 框架

```bash
cd environment
git clone https://github.com/mo-saeed/LiteGS.git litegs
```

### 步骤 3: 安装 CUDA 扩展 (三个子模块)

```bash
pip install --no-build-isolation environment/litegs/submodules/simple-knn
pip install --no-build-isolation environment/litegs/submodules/fused_ssim
pip install --no-build-isolation environment/litegs/submodules/gaussian_raster
```

### 步骤 4: 安装 Python 依赖

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install plyfile opencv-python matplotlib tqdm torchmetrics swanlab
```

### 主要依赖

| 包名 | 用途 |
|------|------|
| torch | 深度学习框架 |
| litegs_fused | LiteGS CUDA 光栅化 |
| simple_knn | CUDA kNN 搜素 |
| fused_ssim | CUDA SSIM 损失 |
| torchmetrics | 评估指标 (PSNR/SSIM/LPIPS) |
| plyfile | PLY 点云读写 |
| swanlab | 实验追踪 |

## 训练

```bash
cd environment
python train.py
```

**训练配置：**

| 参数 | 值 | 说明 |
|------|-----|------|
| iterations | 100,000 | 总迭代次数 |
| epochs | 392 | 完整遍历训练集次数 |
| target_primitives | 3,000,000 | 目标高斯球数量 |
| cluster_size | 0 | 关闭聚类 (一次性处理) |
| position_lr_init | 0.00016 | 初始位置学习率 |
| position_lr_final | 0.0000016 | 最终位置学习率 |
| sh_degree | 3 | 球谐函数阶数 |
| test_epochs | 40,80,...,391 | 每~10%评估一次 |

训练约 29 分钟 (NVIDIA GPU)。SwanLab 日志保存在 `output/swanlog/`。

## 评估

```bash
python eval.py
```

评估输出 train/test 两组的 PSNR、SSIM、LPIPS。

## SwanLab 实验追踪

训练过程自动通过 SwanLab 记录, 面板地址: https://swanlab.cn/@chaiyk/hw3-3dgs-scene-reconstruction

记录指标:
- `train/loss` — L1+SSIM 联合损失
- `eval/psnr_testset` — 测试集 PSNR (每 ~10k 迭代)
- `eval/psnr_trainingset` — 训练集 PSNR
- `train/gaussian_count` — 高斯球数量

## 实验结果

### 最终指标 (全分辨率评估)

| 数据集 | PSNR | SSIM | LPIPS |
|--------|:----:|:----:|:-----:|
| Testset | **34.44** | 0.9604 | 0.1409 |
| Trainingset | 37.46 | 0.9719 | 0.1310 |

### PSNR 收敛曲线 (SwanLab 记录)

| 迭代步 | epoch | Test PSNR | Train PSNR |
|:------:|:-----:|:---------:|:----------:|
| 10,455 | 41 | 30.61 | 31.26 |
| 20,655 | 81 | 32.07 | 32.95 |
| 30,855 | 121 | 32.88 | 34.13 |
| 41,055 | 161 | 33.30 | 34.84 |
| 51,255 | 201 | 33.77 | 35.56 |
| 61,455 | 241 | 33.96 | 36.12 |
| 71,655 | 281 | 34.11 | 36.46 |
| 81,855 | 321 | 34.22 | 36.78 |
| 92,055 | 361 | 34.44 | 37.28 |
| **99,960** | **392** | **34.44** | **37.46** |

PSNR 持续收敛, 末尾趋于平缓, 最终模型为最优。

### Loss 收敛

| 阶段 | Loss (L1+SSIM) |
|------|:--------------:|
| 初始 (step 1) | 0.2971 |
| 最终 (step 99960) | 0.0106 |
| 最后 1000 步均值 | 0.0121 |

### 高斯球数量

| 阶段 | 数量 |
|------|:----:|
| 初始 (SfM 点云) | 206,613 |
| 最终 | 2,990,930 |

### 模型文件

```
output/point_cloud/finish/point_cloud.ply    (708 MB)
```

## 文件清单

```
environment/
├── litegs/              # LiteGS 框架 (git clone)
├── train.py             # 训练脚本 (含 SwanLab)
├── eval.py              # 评估脚本
├── requirement.txt      # 依赖列表
└── README.md            # 本文件
```

## 代码说明

`train.py` 中的关键配置:

```python
# 确保 LiteGS 自带的 fused_ssim 优先于 pip 版本
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
    'litegs', 'submodules', 'fused_ssim'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
    'litegs', 'submodules', 'fused_ssim', 'build', 'lib.linux-x86_64-cpython-310'))

# 训练参数
lp_cdo.source_path = "../360_v2/bonsai"
lp_cdo.model_path = "./output"
op_cdo.iterations = 100000
dp_cdo.target_primitives = 3000000
pp_cdo.cluster_size = 0

# 评估间隔 (每~10%)
test_epochs = [40, 80, 120, 160, 200, 240, 280, 320, 360, 391]
```

## 参考

- LiteGS: https://github.com/mo-saeed/LiteGS
- 3D Gaussian Splatting: https://github.com/graphdeco-inria/gaussian-splatting
- Mip-NeRF 360: https://jonbarron.info/mipnerf360/
- SwanLab: https://swanlab.cn