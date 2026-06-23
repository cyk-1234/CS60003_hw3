# Object C: 单图 3D 重建 (Zero123 + NeRF)

使用 Stable Zero123 模型从单张图像生成多视角视图，再用神经辐射场（NeRF）进行 3D 重建。

## 资产类型

生成的 3D 资产是**神经辐射场（Neural Radiance Field / NeRF）**，基于 MLP 的隐式表示。

- 几何表示：MLP 密度场（8 层 × 256 维 + 位置编码）+ 独立颜色网络（2 层，含视角方向条件）
- 渲染器：体渲染（Volume Rendering）+ 后处理（RGB 距白色 < 30 视为背景，连通域只保留最大彩色块 → 正红背景 `(255,0,0)`）
- 多视角生成：Stable Zero123（单图 → 24 视角 DDIM 采样）
- 预处理：自定义背景去除（RGB+HSV+连通域分析 → 纯白背景）
- 训练策略：**50% 前景（alpha>0.3） + 50% 背景（alpha≤0.05）** 混合采样，背景像素 target=纯白 (255,255,255)，轻微惩罚背景 density→0

## 关键修复（retrain_nerf.py）

| 问题 | 根因 | 修复 |
|------|------|------|
| NeRF 渲染 acc 永远 = 1，整张图都"有物体" | `volume_render` 最后一格 dists 设为 `1e10`，density × 1e10 → ∞，alpha 强制 1，吃掉所有样本权重 | 把最后一格 dists 改为与前一格同大（`(far-near)/n_samples`） |
| 前景/背景无法区分，背景有噪色 | 只在前景像素采样，背景 density 和 RGB 无监督 | 训练中 50% 前景 + 50% 背景采样，背景 target = 纯白 `(1,1,1)`，加 `0.001 × bg_density.mean()` 轻惩罚，density 输出用 `softplus(x - 3.0)` 抑制基础值 |
| render_view 依赖 acc 阈值效果不稳 | density 分布在 NeRF 中难以保证 acc=0 | render_view 改用颜色距离 + 连通域分析：距白色 < 30 的像素被视为背景，只保留中心最大彩色块，其余强制置红 (255,0,0) |

## 发送内容

复现本实验仅需发送以下文件（不含生成输出）：

```
object_C/
├── README.md
├── train_zero123_nerf.py        # 完整流程入口（Step 4 内部调用 retrain_nerf.py）
├── retrain_nerf.py              # NeRF 训练与渲染（可独立运行，基于已有 views/）
├── rerender.py                    # 仅重渲染（已训好的 best_nerf.pth，可重复运行）
├── object_C.jpg                   # 输入：单张物体照片（原始）
└── load/
    └── zero123/
        └── sd-objaverse-finetune-c_concat-256.yaml
```

> 运行时自动生成：`outputs/`（多视角视图、渲染图、NeRF 模型权重）、`swanlog/`（SwanLab 日志）。

## 初始文件结构（运行前）

接收者收到上述文件后，目录结构如下：

```
object_C/
├── README.md
├── train_zero123_nerf.py
├── retrain_nerf.py
├── rerender.py
├── object_C.jpg
└── load/
    └── zero123/
        └── sd-objaverse-finetune-c_concat-256.yaml
```

## 运行后生成的文件结构

首次训练完成后：

```
object_C/
├── ...
├── swanlog/
└── outputs/object_C/
    ├── views/                       # Zero123 生成的 24 张去背景视图（纯白背景）
    │   ├── view_000_az+0_el+15.png
    │   ├── view_001_az+15_el+15.png
    │   └── ...
    ├── renders/                     # NeRF 渲染图
    │   ├── epoch0000_az+0.png ...  # 每 200 epoch 渲染 4 张（az=0,90,180,270）
    │   ├── final_az+0.png ...        # 最终 24 视角渲染（正红背景 `(255,0,0)`）
    │   └── training_curves.png        # Loss & PSNR 曲线
    ├── best_nerf.pth                 # 训练过程中 loss 最低的 NeRF 模型权重
    └── final_nerf.pth                # 最终 NeRF 模型权重
```

## 与原始 Zero123 的差异

本实验基于 Stable Zero123 (`stable-zero123`) 的预训练权重，但采用了自定义的推理和训练流程：

| 差异项 | 原始 Zero123 | 本实验版本 |
|--------|-------------|------------|
| 推理框架 | 原始 Diffusers 推理 | 自定义 DDIM 采样器 + 手动条件构建 |
| 3D 重建 | 不包含 | 自建 NeRF 模型（MLP + 体渲染） |
| 实验日志 | 不支持 | 集成 SwanLab（Loss / PSNR / 渲染图） |
| 条件格式 | 字典 + 列表 | 字典 + 列表（手动适配） |
| 渲染背景输出 | 依赖模型输出 | 后处理：RGB 距白色 < 30 视为背景，连通域只保留中心最大彩色块，强制正红背景 `(255,0,0)` |

## 运行环境

- **操作系统**: Linux (Ubuntu)
- **Python**: 3.10.14
- **CUDA**: 12.8
- **GPU**: NVIDIA GeForce RTX 5070 Ti（或任何支持 CUDA 的 GPU，推荐 16GB+ VRAM）
- **虚拟环境**: `venv/`（位于项目根目录）

## 依赖包

核心依赖：

| 包名 | 版本 | 说明 |
|------|------|------|
| torch | 2.12.0 | 深度学习框架 |
| torchvision | 0.27.0 | 图像处理 |
| numpy | 2.2.6 | 数值计算 |
| pillow | 12.2.0 | 图像处理 |
| matplotlib | — | 绘制 Loss / PSNR 曲线 |
| tqdm | — | 进度条 |
| swanlab | 0.7.19 | 实验追踪可视化 |
| omegaconf | 2.3.1 | 配置管理 |
| opencv-python | — | 图像处理（连通域分析、腐蚀/膨胀） |
| einops | — | 张量操作 |
| kornia | — | 图像变换 |
| clip | 1.0 | OpenAI CLIP（从 GitHub 安装） |

### 特殊依赖安装

```bash
pip install git+https://github.com/openai/CLIP.git
pip install git+https://github.com/CompVis/taming-transformers.git
```

## 安装步骤

1. 激活虚拟环境：`source ../venv/bin/activate`
2. 安装基础依赖（见上方列表）
3. 安装特殊依赖（见上方）
4. 确保本地 latent-diffusion 仓库可用（位于 `/tmp/ldm_repo/`，训练脚本自动导入）

## 运行命令

**推荐完整流程：运行 `train_zero123_nerf.py`（Zero123 多视角生成 → NeRF 10000 epoch 训练）**：

```bash
cd object_C
python train_zero123_nerf.py
```

`train_zero123_nerf.py` 的 Step 4 会通过 subprocess 调用 `retrain_nerf.py` 完成 NeRF 的 10000 epoch 训练和最终 24 视角渲染。

**只重跑 NeRF（`views/` 已存在时）**：

```bash
cd object_C
python retrain_nerf.py
```

**只重渲染（NeRF 已训好，只想重新输出 24 视角的 PNG）**：

```bash
cd object_C
python rerender.py
```

会加载 `outputs/object_C/best_nerf.pth` 并重新渲染全部 24 个视角到 `renders/final_az{0..345}.png`。

### 训练参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 输入图像 | `object_C.jpg` | 原始单张物体照片 |
| 多视角数量 | 24 | 绕 Y 轴均匀分布（0°~345°） |
| 视角高度 | 15° | 固定仰角 |
| DDIM 步数 | 50 | 去噪步数 |
| NeRF 训练轮数 | 10000 | 总训练 epoch |
| 批大小 | 2048 | 每次采样的光线数 |
| 粗采样点 | 64 | 每条光线的粗采样点 |
| 渲染采样点 | 128 | 渲染时每条光线采样 |
| 学习率 | 5e-4，CosineAnnealingLR → 1e-5 | Adam 优化器 |
| 前景/背景采样比例 | 50% / 50% | alpha>0.3 视为前景，alpha≤0.05 视为背景；背景 target=纯白 `(1,1,1)`，加 `0.001 × bg_density.mean()` 轻微 density 惩罚 |
| density 激活 | `softplus(x - 3.0)` | 负偏移抑制基础 density，让密度场在空区域自然趋近于 0 |
| 训练日志间隔 | 每 50 epoch | 记录 train loss / PSNR |
| 验证 & 渲染间隔 | 每 200 epoch | az=0,90,180,270 四视角 |

## 训练流程

训练分为 5 个阶段：

1. **背景去除**：训练脚本内联执行
   - 对输入图像做 ① RGB 距离 + HSV 饱和度判据识别背景色
   - 对图像边界发起 flood-fill 把与背景相连的区域标为背景
   - 通过连通域分析（`cv2.connectedComponentsWithStats`）保留最大、且靠近图像中心的 blob
   - 形态学腐蚀 1px，将边界像素统一置白 `(255,255,255)`
2. **加载 Zero123 模型**：加载预训练的 Stable Zero123 权重和配置
3. **生成 CLIP 嵌入**：对输入图像提取 CLIP 视觉嵌入和 VAE 潜在编码
4. **多视角生成**：使用 DDIM 采样器生成 24 个不同视角的图像
5. **NeRF 训练**（在 `retrain_nerf.py` 内执行）：以生成的多视角图像为监督信号，训练 NeRF 模型
   - **50% 前景 (alpha > 0.3)** + **50% 背景 (alpha ≤ 0.05)** 混合采样；背景像素 target = 纯白 `(1,1,1)`，加 `0.001 × bg_density.mean()` 轻惩罚
   - density 激活使用 `softplus(x - 3.0)`，抑制空区域 density，让背景 RGB 自然变白
   - 每 50 epoch 记录 train loss / PSNR（到 SwanLab & stdout）
   - 每 200 epoch 在 az=0,90,180,270 四视角做验证与渲染

### 训练期间日志输出（节选）

```
Loaded 24 training views.
NeRF train: 100%|██████████| 10000/10000
epoch  5600 | train loss=0.015394 psnr=18.13 | val mse=0.018085 psnr=17.98
epoch  6400 | train loss=0.010294 psnr=19.87 | val mse=0.016900 psnr=18.32
epoch  7200 | train loss=0.007580 psnr=21.20 | val mse=0.012549 psnr=19.59
epoch  8600 | train loss=0.002887 psnr=25.40 | val mse=0.011647 psnr=20.02
epoch  9800 | train loss=0.005725 psnr=22.42 | val mse=0.011230 psnr=20.18
epoch  9999 | train loss=0.005410 psnr=22.67 | val mse=0.011016 psnr=20.26
Training finished. Best loss: 0.002887
Generating final 24 views...
```

## 训练 Loss / PSNR 曲线

训练结束后，`renders/training_curves.png` 会生成：

- 左图：Loss 曲线（训练 Loss 平滑曲线 + 每 200 epoch 验证 Loss 标记）
- 右图：PSNR 曲线（训练 PSNR + 每 200 epoch 验证 PSNR）

坐标轴：
- 横轴：epoch（0 ~ 10000）
- 左纵轴（Loss）：MSE，越小越好（典型范围 ~0.30 → ~0.005）
- 右纵轴（PSNR）：dB，越大越好（典型范围 ~5 → ~25）

## 渲染后处理说明（关键）

`retrain_nerf.py` 的 `render_view()` 函数对 NeRF 体渲染的原始 RGB 做两步后处理，保证背景**正红**：

1. **颜色距离阈值**：计算每个像素 RGB 与白色 (255,255,255) 的欧氏距离，距离 < 30 的像素视为背景候选
2. **连通域分析**：用 `cv2.connectedComponentsWithStats` 找出中心附近最大的彩色连通块，其余所有像素置红 `(255,0,0)`
3. **密度场偏移**：MLP 的 density 输出为 `softplus(x - 3.0)`，抑制基础 density，配合训练时 `0.001 × bg_density.mean()` 轻微惩罚，让背景区域 density→0、RGB→白（然后被后处理替换为红）

**设计理由**：物体由黑白灰色系构成（mean RGB ≈ [170, 170, 155]），正红色 `(255,0,0)` 与灰度值在颜色空间无重叠，便于后续点云处理时通过颜色阈值（R 通道高、G/B 通道低）精确区分前景与背景。

代码入口：`object_C/retrain_nerf.py` 的 `render_view()` 函数（约 262~317 行）。

## 输出说明

训练完成后，输出目录包含：

- `views/`：24 张去背景视图（256×256 PNG，纯白背景）
- `renders/`：NeRF 训练过程和最终的渲染图
  - 每 200 epoch 保存 az=0,90,180,270 四张
  - 最终保存 24 视角完整渲染（`final_az*.png`）
  - 训练曲线 `training_curves.png`
- `best_nerf.pth`：训练过程中 loss 最低的 NeRF 模型检查点
- `final_nerf.pth`：最后一轮的 NeRF 模型检查点

### SwanLab 可视化

训练过程中 SwanLab 实时记录：训练 Loss、训练 PSNR、验证 Loss、验证 PSNR、渲染图（每 200 epoch 一组）。

## 生成的 3D 资产

### 类型：神经辐射场（NeRF）

最终生成的 3D 物体是一个**基于 MLP 的神经辐射场**，包含：

- **密度场**：8 层 MLP（256 维隐藏层），输入为位置编码后的 3D 坐标
- **颜色场**：2 层 MLP（128 维隐藏层），输入为密度网络的中间特征 + 视角方向编码
- **位置编码**：频率编码 sin/cos（坐标 L=10，方向 L=4），将 3D 坐标/方向映射到高维空间
- **体渲染**：沿光线积分密度和颜色，输出 RGB 图像

## 再次运行

如需重新跑一次完整流程（会覆盖已有的 `views/`、`renders/` 和 `.pth`）：

```bash
cd object_C
python train_zero123_nerf.py     # 完整跑完：去背景 → 多视角 → NeRF 10000 epoch → 24 视角渲染
```

如只需重新训练 NeRF（`views/` 已存在）：

```bash
cd object_C
python retrain_nerf.py           # 只重跑 NeRF，10000 epoch
```

如只想用已训好的 `best_nerf.pth` 重新渲染 24 个视角（最快路径，几秒内跑完）：

```bash
cd object_C
python rerender.py
```
