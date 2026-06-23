# Object B: 3D 物体生成 (DreamFusion + threestudio)

使用 threestudio 框架和 DreamFusion 算法，从文本描述生成 3D 物体（新鲜西红柿）。

## 资产类型

生成的 3D 资产是**隐式神经辐射场（Implicit Neural Radiance Field / NeRF）**，而非 Mesh。

- 几何表示：`ImplicitVolume`（隐式体积，基于 MLP 的密度场）
- 渲染器：`NeRFVolumeRenderer`（体渲染）
- 材质：`DiffuseWithPointLightMaterial`（漫反射+点光源）
- 位置编码：`ProgressiveBandFrequency`（纯 PyTorch 实现，不依赖 tinycudann）

## 发送内容

复现本实验仅需发送以下文件（约 27MB，不含生成输出）：

```
object_B/
├── README.md                        # 本文件
├── object_B.yaml                    # 训练配置文件
├── custom/                          # 自定义扩展目录（空目录，启动必需）
│   └── put_custom_extensions_here
└── threestudio/                     # threestudio 框架（含 SwanLab 集成修改）
    ├── launch.py                    # 训练入口脚本（含 SwanLab 集成）
    ├── swanlab_logger.py            # SwanLab 自定义 Logger
    ├── setup.py                     # 安装脚本
    ├── requirements.txt             # 框架依赖
    ├── threestudio/
    │   ├── systems/
    │   │   ├── base.py              # 基础系统类（已适配 PyTorch Lightning 2.x）
    │   │   └── dreamfusion.py      # DreamFusion 系统实现
    │   ├── models/
    │   │   ├── geometry/
    │   │   │   ├── base.py
    │   │   │   └── implicit_volume.py  # 隐式体积几何
    │   │   ├── renderers/
    │   │   │   ├── base.py
    │   │   │   └── nerf_volume_renderer.py  # NeRF 体渲染器
    │   │   ├── materials/
    │   │   │   ├── base.py
    │   │   │   └── diffuse_with_point_light.py
    │   │   ├── background/
    │   │   │   ├── base.py
    │   │   │   └── neural_environment_map_background.py
    │   │   ├── prompt_processors/
    │   │   │   ├── base.py
    │   │   │   └── stable_diffusion_prompt_processor.py
    │   │   ├── guidance/
    │   │   │   ├── base.py
    │   │   │   ├── stable_diffusion_guidance.py
    │   │   │   └── zero123_guidance.py
    │   │   ├── networks.py          # 网络定义（MLP, 位置编码）
    │   │   └── isosurface.py
    │   ├── data/
    │   │   └── uncond.py            # 随机相机数据模块
    │   ├── utils/
    │   │   ├── callbacks.py
    │   │   ├── config.py
    │   │   ├── saving.py
    │   │   └── ...                  # 其他工具函数
    │   └── scripts/
    ├── configs/                     # 参考配置文件
    ├── load/                        # 预加载资源（prompt library, 光照等）
    └── extern/                      # 外部依赖
```


## 初始文件结构（运行前）

接收者收到上述文件后，目录结构如下（此时尚无 `outputs/` 和 `.threestudio_cache/`）：

```
object_B/
├── README.md
├── object_B.yaml
├── custom/
│   └── put_custom_extensions_here
└── threestudio/
    ├── launch.py
    ├── swanlab_logger.py
    ├── setup.py
    ├── requirements.txt
    └── threestudio/
        ├── systems/
        ├── models/
        ├── data/
        ├── utils/
        └── scripts/
```

## 运行后生成的文件结构

首次训练完成后，会自动生成以下目录：

```
object_B/
├── ... (上述文件)
├── .threestudio_cache/              # 文生图模型 text embedding 缓存
├── swanlog/                         # SwanLab 实验日志（独立于 outputs）
│   └── run-YYYYMMDD_HHMMSS-xxxxxxxx/
└── outputs/                         # 训练输出目录
    └── object_B/
        └── fresh_tomato_v2@YYYYMMDD-HHMMSS/
            ├── ckpts/               # 模型检查点
            │   ├── last.ckpt
            │   └── epoch=0-step=30000.ckpt
            ├── save/                # 验证渲染图（每 200 步一张）
            ├── configs/             # 训练配置备份
            └── tb_logs/             # TensorBoard 日志
```

## 兼容性说明

### 与原始 threestudio 的差异

本实验使用的 threestudio 与[原始仓库](https://github.com/threestudio-project/threestudio)有以下差异，因此**不能直接用原始 threestudio 替换**：

| 差异项 | 原始 threestudio | 本实验版本 |
|--------|-----------------|-----------|
| PyTorch Lightning | 适配 1.x | 适配 2.x（方法签名不同） |
| SwanLab 支持 | 不支持 | 已集成 SwanLabLogger + 图片回调 |
| 实验日志 | wandb / TensorBoard | SwanLab + TensorBoard |

#### PyTorch Lightning 兼容性

原始 threestudio 针对 PyTorch Lightning 1.x 设计。本实验环境使用 PyTorch Lightning 2.x（`pytorch-lightning==1.9.5`），两者在以下方法签名上存在差异：

- `on_validation_batch_start(batch, batch_idx)` → 需要添加 `dataloader_idx=0` 参数
- `on_validation_batch_end(trainer, pl_module, outputs, batch, batch_idx)` → 需要添加 `dataloader_idx=0` 参数
- `on_before_optimizer_step(optimizer)` → 需要添加 `optimizer_idx=0` 参数
- `val_dataloaders` 返回类型从单个 DataLoader 变为 List[DataLoader]

这些修改已在 `threestudio/threestudio/systems/base.py` 中完成，无需额外处理。

> 如果使用 PyTorch Lightning 1.x，原始 threestudio 可以直接使用，但本实验的 SwanLab 集成仍需手动添加。

## 运行环境

- **操作系统**: Linux (Ubuntu / CentOS)
- **Python**: 3.10.14
- **CUDA**: 12.8
- **GPU**: NVIDIA GeForce RTX 5070 Ti (或任何支持 CUDA 的 GPU)

## 依赖包

核心依赖：

| 包名 | 版本 | 说明 |
|------|------|------|
| torch | 2.12.0 | 深度学习框架 |
| torchvision | 0.27.0 | 图像处理 |
| pytorch-lightning | 1.9.5 | 训练框架 |
| diffusers | 0.38.0 | HuggingFace Diffusers |
| transformers | 5.9.0 | HuggingFace Transformers |
| swanlab | 0.7.19 | 实验追踪可视化 |
| omegaconf | 2.3.1 | 配置管理 |
| numpy | 2.2.6 | 数值计算 |
| pillow | 12.2.0 | 图像处理 |
| imageio | 2.37.3 | 图像/视频 I/O |
| rich | 13.9.4 | 终端美化输出 |
| open3d | 0.19.0 | 3D 数据处理 |
| open-clip-torch | 2.16.0 | CLIP 模型 |
| wandb | 0.27.2 | 可选日志工具 |

## 安装步骤

### 1. 创建虚拟环境

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. 安装 PyTorch

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. 安装基础依赖

```bash
pip install pytorch-lightning omegaconf numpy pillow imageio rich open3d wandb
pip install diffusers transformers open-clip-torch
pip install swanlab
```

### 4. 安装 threestudio

```bash
cd threestudio
pip install -e .
cd ..
```

### 5. 下载 Stable Diffusion 模型

首次运行时会自动从 HuggingFace 下载 `stabilityai/stable-diffusion-2-1-base` 模型，需要网络连接。

## 运行命令

### 训练

```bash
cd object_B
python threestudio/launch.py --config object_B.yaml --train --gpu 0
```

### 参数说明

| 参数 | 说明 |
|------|------|
| `--config` | 配置文件路径 |
| `--train` | 训练模式 |
| `--gpu` | 使用的 GPU 编号 |
| `--resume` | 从检查点恢复训练（可选） |

### 训练配置（object_B.yaml）

```yaml
trainer:
  max_steps: 30000          # 总训练步数
  log_every_n_steps: 1      # 日志记录频率
  val_check_interval: 200   # 验证/渲染间隔步数

data:
  width: 64                 # 渲染分辨率宽
  height: 64                # 渲染分辨率高
  batch_size: 1

system:
  geometry_type: "implicit-volume"  # 隐式体积表示
  prompt: "a fresh plump red tomato, round shape, green stem on top, white background, studio lighting, photorealistic, high quality"
```

## 输出说明

训练完成后，输出目录包含：

- **ckpts/**: 模型检查点，可用于恢复训练或导出
- **save/**: 每 200 步保存的验证渲染图（PNG 格式）
- **swanlog/**: SwanLab 实验日志

### SwanLab 可视化

训练过程中，SwanLab 会实时记录：
- 训练 Loss 曲线（`train/loss_sds`）
- 验证渲染图（`val/render`，单面板，可通过步数滑块切换不同训练阶段的渲染结果）


## 生成的 3D 资产

### 类型：隐式神经辐射场（Implicit NeRF）

最终生成的 3D 物体是一个**隐式场（Implicit Field）**，具体来说是基于 MLP 的神经辐射场。它包含：

- **密度场（Density Field）**: 通过 MLP 网络预测空间中每个点的密度值
- **颜色场（Color Field）**: 通过 MLP 网络预测每个点的 RGB 颜色
- **位置编码**: 使用 ProgressiveBandFrequency 对输入坐标进行频率编码
- **体渲染**: 通过 NeRFVolumeRenderer 沿光线积分密度和颜色

如果需要导出为 Mesh，可以额外使用 Marching Cubes 算法从密度场提取等值面，但这不是本实验的默认输出。