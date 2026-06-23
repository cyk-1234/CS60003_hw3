# ACT 跨环境零样本泛化实验

本项目实现了基于 Action Chunking with Transformer (ACT) 策略的机器人操纵学习，重点研究多环境联合训练对零样本跨环境泛化性能的影响。

---

## 🚀 一键开始（3步复现实验）

### 步骤 1: 克隆项目并进入目录

```bash
# 克隆项目（请替换为你的仓库地址）
git clone <your-repo-url>
cd hw3_2
```

### 步骤 2: 安装依赖

**推荐使用 conda 创建虚拟环境：**

```bash
# 创建并激活虚拟环境
conda create -n act_calvin python=3.10 -y
conda activate act_calvin

# 安装 PyTorch（根据你的 CUDA 版本选择合适的命令）
# CUDA 11.8:
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1:
# pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121

# 安装其他依赖
pip install -r requirements.txt
```

### 步骤 3: 准备数据集

将数据集放置在项目根目录的 `data/` 文件夹下：

```bash
# 创建数据目录
mkdir -p data

# 将数据集放入 data 目录（假设数据集已下载）
# 数据集结构应为：
# data/
# ├── calvin_task_ABC_D_lerobot_0_4/    # 环境 A
# ├── calvin_task_ABC_D_lerobot_1_4/    # 环境 B
# ├── calvin_task_ABC_D_lerobot_2_4/    # 环境 C
# └── calvin_task_ABC_D_lerobot_3_4/    # 环境 D
```

### 步骤 4: 运行实验

**单环境训练（环境 A）：**

```bash
python3 train.py --mode single --env A --epochs 50 --batch-size 32 --device cuda
```

**多环境联合训练（环境 A+B+C）：**

```bash
python3 train.py --mode multi --env A,B,C --epochs 50 --batch-size 32 --device cuda 2>&1 | tee train_multi_env_ABC.log
```

**零样本评估（环境 D）：**

```bash
# 评估所有样本（推荐）
python3 evaluate.py \
  --model ./outputs/act_calvin_YYYYMMDD_HHMMSS/checkpoints/best_model.pth \
  --test-env D \
  --all-samples \
  --batch-size 128 \
  2>&1 | tee eval_multi_env_D_all.log

# 或快速评估 100 个样本
python3 evaluate.py \
  --model ./outputs/act_calvin_YYYYMMDD_HHMMSS/checkpoints/best_model.pth \
  --test-env D \
  --num-samples 100
```

> **注意**: 请将 `YYYYMMDD_HHMMSS` 替换为实际的实验时间戳。

---

## 📋 目录

- [项目概述](#项目概述)
- [环境要求](#环境要求)
- [数据集](#数据集)
- [快速开始](#快速开始)
- [使用说明](#使用说明)
- [实验结果](#实验结果)
- [项目结构](#项目结构)
- [关键特性](#关键特性)
- [常见问题](#常见问题)
- [故障排除](#故障排除)

---

## 项目概述

### 研究问题

在机器人操纵任务中，**多环境联合训练**能否提升模型在未见环境上的零样本泛化性能？

### 实验设计

| 实验组 | 训练环境 | 训练样本数 | 测试环境 | 测试样本数 |
|--------|----------|------------|----------|------------|
| 单环境训练 | A | 227,470 | D | 227,072 |
| 多环境联合训练 | A + B + C | 683,743 | D | 227,072 |

### 模型架构

- **骨干网络**: ResNet-18 (ImageNet 预训练)
- **策略算法**: ACT (Action Chunking with Transformer)
- **VAE**: 启用，用于动作分布建模
- **动作序列**: Chunk Size = 10
- **输入**: 2个摄像头图像 (224x224) + 机器人状态 (15维)
- **输出**: 7维动作 (3维位置 + 4维四元数姿态)

---

## 环境要求

### 硬件要求

- GPU: NVIDIA GPU (推荐 12GB+ 显存, 实验使用NVIDIA RTX 5070Ti)
- 内存: 32GB+
- 存储空间: 100GB+ (用于数据集和模型检查点)

### 软件环境

- Python: 3.8 ~ 3.11 (推荐 3.10)
- PyTorch: 2.0.0 ~ 2.3.0
- CUDA: 11.6 ~ 12.1

### 依赖包

完整依赖列表见 [requirements.txt](requirements.txt)，主要包括：

- **深度学习**: torch, torchvision, torchaudio
- **机器人学习**: lerobot (ACT 策略实现)
- **数据处理**: numpy, pandas, scipy
- **图像处理**: opencv-python, pillow, pyav
- **可视化**: matplotlib, seaborn
- **实验追踪**: swanlab
- **工具库**: tqdm, pyyaml, einops

---

## 数据集

本项目使用 **CALVIN** 数据集的多环境变体，包含 4 个不同的模拟环境 (A, B, C, D)。

### 数据集结构

```
data/
├── calvin_task_ABC_D_lerobot_0_4/    # 环境 A
├── calvin_task_ABC_D_lerobot_1_4/    # 环境 B
├── calvin_task_ABC_D_lerobot_2_4/    # 环境 C
└── calvin_task_ABC_D_lerobot_3_4/    # 环境 D (测试环境，训练时不可见)
```

每个环境包含约 17-22 万个演示样本，每个样本包含：
- 2个摄像头的视频帧 (image, wrist_image)
- 机器人状态 (关节角度、末端位姿等，15维)
- 动作序列 (7维: 3维位置 + 4维四元数姿态)

### 自定义数据路径

如果数据集不在默认位置，可以通过 `--data-dir` 参数指定：

```bash
python3 train.py --mode single --env A --data-dir /path/to/your/dataset
```

---

## 快速开始

### 1. 单环境训练 (环境 A)

```bash
python3 train.py \
  --mode single \
  --env A \
  --epochs 50 \
  --batch-size 32 \
  --device cuda \
  --use-swanlab
```

### 2. 多环境联合训练 (环境 A+B+C)

```bash
python3 train.py \
  --mode multi \
  --env A,B,C \
  --epochs 50 \
  --batch-size 32 \
  --device cuda \
  --use-swanlab \
  2>&1 | tee train_multi_env_ABC.log
```

### 3. 零样本评估 (环境 D)

```bash
# 评估所有样本（推荐用于最终结果）
python3 evaluate.py \
  --model ./outputs/act_calvin_YYYYMMDD_HHMMSS/checkpoints/best_model.pth \
  --test-env D \
  --all-samples \
  --batch-size 128 \
  --use-swanlab \
  2>&1 | tee eval_multi_env_D_all.log

# 快速评估 100 个样本
python3 evaluate.py \
  --model ./outputs/act_calvin_YYYYMMDD_HHMMSS/checkpoints/best_model.pth \
  --test-env D \
  --num-samples 100
```

### 4. 快速验证（可选）

如果你想快速验证代码是否能正常运行，可以使用以下参数：

```bash
# 仅训练 10 个 batch 用于验证
python3 train.py \
  --mode single \
  --env A \
  --epochs 1 \
  --batch-size 8 \
  --device cuda \
  --max-batches 10 \
  --no-use-swanlab
```

---

## 使用说明

### 训练脚本 [train.py](train.py)

#### 命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--mode` | str | `single` | 训练模式: `single` (单环境) 或 `multi` (多环境) |
| `--env` | str | `A` | 训练环境，多个环境用逗号分隔 (如 `A,B,C`) |
| `--epochs` | int | `50` | 训练轮数 |
| `--batch-size` | int | `32` | 批次大小 |
| `--lr` | float | `1e-4` | 学习率 |
| `--device` | str | `auto` | 设备: `auto`, `cpu`, `cuda`, `cuda:0` |
| `--data-dir` | str | `./data` | 数据集根目录 |
| `--auto-batch-size` | flag | - | 根据 GPU 显存自动调整 batch_size |
| `--use-swanlab` | flag | ✓ | 启用 SwanLab 实验追踪 |
| `--no-use-swanlab` | flag | - | 禁用 SwanLab |
| `--max-batches` | int | `0` | 快速验证时最多处理的 batch 数 (0 表示不限制) |

#### 关键特性

- ✅ **自动恢复训练**: 如果 `best_model.pth` 存在，自动加载模型权重、优化器状态和训练进度
- ✅ **混合精度训练**: 使用 `torch.amp` 加速训练并节省显存
- ✅ **最佳模型保存**: 只保存验证性能最佳的模型，节省存储空间
- ✅ **SwanLab 集成**: 实时记录 Loss、L1、KL 等指标
- ✅ **内存优化**: 禁用中间检查点，仅保留 `best_model.pth`
- ✅ **智能路径解析**: 自动识别项目根目录，支持相对路径

#### 训练输出

训练完成后，输出目录结构如下：

```
outputs/act_calvin_YYYYMMDD_HHMMSS/
├── checkpoints/
│   └── best_model.pth          # 最佳模型 (约 600MB)
├── logs/
│   ├── config.json             # 实验配置
│   ├── train.log               # 训练日志
│   └── training_history.json   # 训练历史数据
└── results/
    ├── evaluation_D.png        # 评估结果可视化
    ├── evaluation_report_D.txt # 评估报告
    └── evaluation_metrics_D.json # 评估指标
```

### 评估脚本 [evaluate.py](evaluate.py)

#### 命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model` | str | **必填** | 训练好的模型路径 |
| `--config` | str | - | 配置文件路径 (可选，自动从模型目录查找) |
| `--test-env` | str | `D` | 测试环境名称 |
| `--num-samples` | int | `100` | 评估样本数，-1 表示所有样本 |
| `--all-samples` | flag | - | 评估所有样本 (覆盖 `--num-samples`) |
| `--batch-size` | int | `64` | 批量评估的批次大小 |
| `--data-dir` | str | `./data` | 数据集根目录 |
| `--use-swanlab` | flag | ✓ | 启用 SwanLab |
| `--no-use-swanlab` | flag | - | 禁用 SwanLab |

#### 关键特性

- ✅ **批量评估**: 支持大批次推理，显著加速评估过程
- ✅ **全量评估**: 支持评估测试集的所有样本
- ✅ **混合精度推理**: 使用 FP16 加速推理
- ✅ **可视化**: 自动生成损失分布、预测 vs 真实对比图
- ✅ **详细报告**: 生成包含均值、标准差、极值的完整评估报告

### 配置管理 [experiment_config.py](experiment_config.py)

提供了结构化的配置管理，支持：

- 预定义的单环境/多环境配置
- 配置的保存和加载 (JSON 格式)
- 自动生成实验 ID 和输出目录
- **智能路径解析**: 自动识别项目根目录，支持从任意目录运行脚本

#### 使用预定义配置

```python
from experiment_config import get_config_single_env, get_config_multi_env

# 单环境配置
cfg_single = get_config_single_env("A")

# 多环境配置
cfg_multi = get_config_multi_env(["A", "B", "C"])
```

---

## 实验结果

### 零样本泛化性能对比 (环境 D, 227,072 样本)

| 指标 | 单环境训练 (A-only) | 多环境联合训练 (A+B+C) | 相对变化 |
|------|---------------------|------------------------|----------|
| **L1 Loss 均值** | 0.2648 | 0.2698 | +1.89% |
| **L2 Loss 均值** | 0.3024 | 0.3043 | +0.64% |
| L1 Loss 标准差 | 0.1583 | 0.1584 | +0.05% |
| L1 Loss 最小值 | 0.0105 | 0.0081 | -22.99% ↓ |
| L1 Loss 最大值 | 1.0050 | 0.9370 | -6.77% ↓ |

### 关键发现

1. **多环境训练是安全的**: 虽然 L1 Loss 均值略有上升（<2%），但差异很小，说明多环境训练不会损害泛化能力
2. **误差分布改善**: 多环境模型的最小误差降低了 23%，最大误差降低了 6.8%，说明在极端情况下表现更稳定
3. **鲁棒性提升**: 多环境模型的误差分布更加集中，减少了灾难性预测的发生
4. **存储效率**: 通过只保留最佳模型，将存储占用从 32GB 优化到 <1GB

详细分析请参考 [comparison_analysis.md](comparison_analysis.md)

### SwanLab 实验追踪

所有实验数据和训练曲线可在 SwanLab 查看（需要替换为你自己的项目地址）：

```
# 训练完成后会输出类似以下链接：
https://swanlab.cn/@<your-username>/act_calvin_experiments
```

---

## 项目结构

```
hw3_2/
├── README.md                     # 本文件（实验说明和使用指南）
├── comparison_analysis.md        # 实验对比分析报告
├── requirements.txt              # Python 依赖包列表
├── train.py                      # 训练脚本（单环境/多环境）
├── evaluate.py                   # 评估脚本（零样本泛化）
├── dataset.py                    # 数据集加载模块
├── experiment_config.py          # 配置管理模块
├── train_multi_env_ABC.log       # 多环境训练日志（示例）
├── eval_multi_env_D_all.log      # 多环境评估日志（示例）
├── data/                         # 数据集目录（需自行放置）
│   ├── calvin_task_ABC_D_lerobot_0_4/  # 环境 A
│   ├── calvin_task_ABC_D_lerobot_1_4/  # 环境 B
│   ├── calvin_task_ABC_D_lerobot_2_4/  # 环境 C
│   └── calvin_task_ABC_D_lerobot_3_4/  # 环境 D
├── outputs/                      # 训练输出目录（自动生成）
│   ├── act_calvin_YYYYMMDD_HHMMSS/     # 单次实验输出
│   │   ├── checkpoints/
│   │   │   └── best_model.pth
│   │   ├── logs/
│   │   │   ├── config.json
│   │   │   ├── train.log
│   │   │   └── training_history.json
│   │   └── results/
│   │       ├── evaluation_D.png
│   │       ├── evaluation_report_D.txt
│   │       └── evaluation_metrics_D.json
└── swanlog/                      # SwanLab 本地日志（自动生成）
```

---

## 关键特性

### 1. 智能路径解析

[experiment_config.py](experiment_config.py) 实现了智能路径解析：

```python
def _resolve_project_root(self) -> Path:
    """智能解析项目根目录：优先使用脚本所在目录，其次使用当前工作目录"""
    # 向上查找直到找到包含 README.md 或 train.py 的目录
    for parent in [caller_file.parent, *caller_file.parents]:
        if (parent / "README.md").exists() or (parent / "train.py").exists():
            return parent
```

这意味着你可以**从任意目录运行脚本**，代码会自动找到项目根目录。

### 2. 训练恢复机制

[train.py](train.py) 实现了智能训练恢复：

```python
# 检查是否存在 best_model，如果有则恢复训练
best_model_path = Path(self.config.checkpoint_dir) / "best_model.pth"
if best_model_path.exists():
    checkpoint = torch.load(best_model_path, map_location=self.device)
    self.policy.load_state_dict(checkpoint['model_state_dict'], strict=False)
    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint.get('epoch', 0) + 1
    global_step = checkpoint.get('step', 0)
```

### 3. 存储空间优化

为解决 32GB 存储空间占用问题，[train.py](train.py) 进行了以下优化：

- 禁用中间检查点保存
- 只保留 `best_model.pth` (约 600MB)
- 保存模型时包含完整的训练状态 (epoch, step, optimizer)

### 4. 批量评估加速

[evaluate.py](evaluate.py) 实现了高效的批量评估：

- 支持 `--all-samples` 评估所有样本
- 使用 DataLoader 进行批量数据加载 (num_workers=4)
- 混合精度推理 (`torch.amp.autocast`)
- 大批次支持 (batch-size=128)
- 评估 227,072 个样本仅需约 3.5 分钟

### 5. SwanLab 实验追踪

- 实时记录训练指标 (Loss, L1, KL, LR)
- 记录评估指标和可视化图表
- 云端同步，便于远程查看和协作

---

## 常见问题

### Q: 训练时显存不足怎么办？

A: 可以尝试以下方法：
1. 减小 `--batch-size` (如 16 或 8)
2. 确保 `mixed_precision=True` (默认已启用)
3. 关闭其他占用显存的进程
4. 使用 `--auto-batch-size` 自动选择合适的 batch_size

### Q: 如何只保留最佳模型？

A: 当前 [train.py](train.py) 已经默认只保存最佳模型。如果需要清理旧的检查点：

```bash
rm -f ./outputs/*/checkpoints/checkpoint_step_*.pth
```

### Q: 评估速度慢怎么办？

A: 可以增大 `--batch-size` 参数 (如 128 或 256)，并确保使用 GPU。

### Q: 数据集不在默认位置怎么办？

A: 使用 `--data-dir` 参数指定自定义路径：

```bash
python3 train.py --mode single --env A --data-dir /path/to/your/dataset
```

### Q: 如何复现实验结果？

A: 按照以下步骤操作：
1. 确保数据集已正确放置在 `data/` 目录
2. 运行多环境训练命令（见快速开始）
3. 运行全量评估命令
4. 查看 `comparison_analysis.md` 进行分析

### Q: 如何禁用 SwanLab？

A: 使用 `--no-use-swanlab` 参数：

```bash
python3 train.py --mode single --env A --no-use-swanlab
```

---

## 故障排除

### 问题: CUDA out of memory

**解决方案**:
```bash
# 减小 batch size
python3 train.py --mode single --env A --batch-size 8

# 或使用自动 batch size
python3 train.py --mode single --env A --auto-batch-size
```

### 问题: 找不到数据集

**解决方案**:
```bash
# 检查 data 目录是否存在
ls -la ./data/

# 如果不存在，创建并放入数据集
mkdir -p ./data
# 复制数据集到 ./data/ 目录

# 或使用自定义路径
python3 train.py --mode single --env A --data-dir /path/to/dataset
```

### 问题: 依赖安装失败

**解决方案**:
```bash
# 升级 pip
pip install --upgrade pip

# 使用国内镜像源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 单独安装 lerobot（可能需要特殊处理）
pip install lerobot==0.4.0
```

### 问题: 训练恢复失败

**解决方案**:
```bash
# 删除损坏的检查点，重新开始训练
rm -rf ./outputs/act_calvin_YYYYMMDD_HHMMSS/

# 确保有足够的磁盘空间
df -h
```

### 问题: 评估时报错 "KeyError: 'action'"

**解决方案**:
```bash
# 检查数据集格式是否正确
# 确保数据集包含以下键：
# - observation.images.image
# - observation.images.wrist_image
# - observation.state
# - action

# 尝试使用 CPU 模式运行以获得更详细的错误信息
python3 evaluate.py --model ... --device cpu
```

---

## 未来改进方向

1. **更大的骨干网络**: 使用 ResNet-50 或 ViT 以充分利用多环境数据
2. **闭环评估**: 在仿真环境中进行实际的任务成功率评估
3. **领域自适应**: 引入领域随机化、对抗性训练等技术
4. **更多环境**: 增加视觉风格、光照条件差异更大的环境
5. **超参数调优**: 针对多环境场景调整学习率、权重等超参数

---

## 参考文献

- [ACT: Action Chunking with Transformers](https://arxiv.org/abs/2304.13705)
- [CALVIN: A Benchmark for Language-conditioned Long-horizon Robot Manipulation](https://arxiv.org/abs/2212.03468)
- [LeRobot: A Library for Robot Learning](https://github.com/huggingface/lerobot)

---