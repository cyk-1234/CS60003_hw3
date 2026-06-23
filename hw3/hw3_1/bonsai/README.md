# 3D Gaussian Splatting — Bonsai Scene Reconstruction

基于原生 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 框架对 Mip-NeRF 360 数据集中的 **bonsai** 场景进行三维重建与渲染, 训练过程通过 **SwanLab** 实时追踪。

## 快速复刻

### 你需要准备

```
hw3_1/
├── 360_v2/bonsai/                  # 数据 (需自行准备)
│   ├── images/                     # 图像 (292 张)
│   └── sparse/0/                   # COLMAP 稀疏重建
│       ├── cameras.bin
│       ├── images.bin
│       └── points3D.bin
└── bonsai/                         # 本项目 (从 GitHub 克隆 + 本仓库代码)
    ├── train.py                    # 训练脚本 (含 SwanLab)
    ├── eval.py                     # 评估脚本
    ├── render.py                   # 渲染脚本
    ├── scene/                      # 场景加载模块
    ├── gaussian_renderer/          # CUDA 光栅化渲染器
    ├── submodules/                 # CUDA 扩展
    │   ├── diff-gaussian-rasterization/
    │   ├── simple-knn/
    │   └── fused-ssim/
    ├── arguments/ utils/ lpipsPyTorch/
    ├── environment.yaml
    └── README.md                   # 本文件
```

### 步骤 1: 克隆官方 3DGS 仓库

```bash
git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive
```

### 步骤 2: 创建环境并安装依赖

```bash
conda env create -f environment.yml
conda activate gaussian_splatting
pip install lpips swanlab
```

若不用 conda, 手动安装:

```bash
python3.10 -m venv venv && source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install plyfile tqdm lpips swanlab

# 编译 CUDA 扩展
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
pip install submodules/fused-ssim
```

### 步骤 3: 复制本仓库自定义文件

将 `train.py`, `eval.py` 放入 3DGS 根目录 (覆盖官方 train.py)。

## 训练

```bash
python train.py \
    -s ../360_v2/bonsai \
    -m ./output \
    --eval \
    --resolution 2 \
    --iterations 100000 \
    --test_iterations 10000 20000 30000 40000 50000 60000 70000 80000 90000 100000 \
    --save_iterations 100000 \
    --disable_viewer \
    --quiet
```

**训练参数说明：**

| 参数 | 值 | 含义 |
|------|-----|------|
| `-s` | `../360_v2/bonsai` | 数据路径 |
| `-m` | `./output` | 输出目录 |
| `--eval` | — | LLFF 分割 (每 8 张取 1 张为测试集) |
| `--resolution` | 2 | 半分辨率 (节省显存) |
| `--iterations` | 100000 | 总迭代次数 |
| `--test_iterations` | 10 个节点 | 评估节点 (每 1 万步) |
| `--save_iterations` | 100000 | 保存最终模型 |

训练约 74 分钟。SwanLab 日志保存在 `output/swanlog/`。

## 评估

```bash
python eval.py
```

评估脚本对 train/test 集分别计算 PSNR、SSIM、LPIPS。

## SwanLab 实验追踪

面板: https://swanlab.cn/@chaiyk/hw3-3dgs-scene-reconstruction

记录指标:
- `train/loss_l1` / `train/loss_total` — 训练损失
- `test/psnr` / `train/psnr` — 验证集 PSNR
- `test/l1` / `train/l1` — 验证集 L1 Loss
- `stats/total_points` — 高斯球数量
- 渲染预览图 (render vs GT)

## 实验结果

### 最终指标

#### 半分辨率评估 (训练时, resolution=2)

| 数据集 | PSNR | SSIM | LPIPS |
|--------|:----:|:----:|:-----:|
| Test | **33.20** | — | — |
| Train | 35.04 | — | — |

> 注: 训练时以半分辨率评估, 仅记录 PSNR。

#### 全分辨率评估 (训练后, resolution=1)

| 数据集 | PSNR | SSIM | LPIPS |
|--------|:----:|:----:|:-----:|
| Test | **31.91** | 0.9339 | 0.2896 |
| Train | 33.13 | 0.9419 | 0.2847 |

> 注: 全分辨率下 PSNR 低于半分辨率属于正常现象, 因为高分辨率图像对细节要求更高。

### PSNR 收敛曲线 (半分辨率, SwanLab 记录)

| 迭代 | Test PSNR | Train PSNR |
|:----:|:---------:|:----------:|
| 10k | 30.65 | 32.13 |
| 20k | 31.96 | 33.89 |
| 30k | 32.38 | 34.00 |
| 40k | 32.69 | 34.62 |
| 50k | 32.81 | 34.91 |
| 60k | 32.87 | 34.76 |
| 70k | 32.94 | 34.78 |
| 80k | 33.07 | 34.93 |
| 90k | 33.10 | 34.96 |
| **100k** | **33.20** | **35.04** |

PSNR 持续上升, 100k 步时达到最优, 最终模型为最优。

### 训练 Loss 收敛

| 阶段 | Total Loss (L1+λ·SSIM) |
|------|:----------------------:|
| 初始 | 0.2108 |
| 最终 | 0.0154 |
| 最后 1000 步均值 | 0.0171 |

Loss 持续下降, 末尾趋于平缓, 模型已充分收敛。

### 高斯球数量

| 阶段 | 数量 |
|------|:----:|
| 初始 (SfM 点云) | 1,053,144 |
| 最终 | 1,066,285 |

### 模型文件

```
output/point_cloud/iteration_100000/point_cloud.ply    (252 MB)
```

## 文件清单

```
bonsai/
├── arguments/                          # 参数解析
├── gaussian_renderer/                  # CUDA 光栅化渲染器
├── lpipsPyTorch/                       # LPIPS 感知损失
├── scene/                              # 场景加载、高斯模型
├── submodules/                         # CUDA 扩展
│   ├── diff-gaussian-rasterization/
│   ├── simple-knn/
│   └── fused-ssim/
├── utils/                              # 工具函数
├── train.py                            # 训练脚本 (含 SwanLab)
├── eval.py                             # 评估脚本
├── render.py                           # 渲染脚本
├── environment.yml                     # Conda 环境
└── README.md                           # 本文件
```

## License

基于 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria, GRAPHDECO), 遵循其 LICENSE.md 条款。