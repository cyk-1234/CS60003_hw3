# Object A: 3D Gaussian Splatting 多视角重建

从单目视频 `object_A.mp4` 中提取多视角帧，通过 COLMAP 估计相机位姿，使用 3D Gaussian Splatting (bonsai-style) 进行 3D 重建。

## 模型位置

| 模型 | 路径 | 说明 |
|------|------|------|
| 最终模型 | `gs_output/checkpoint_30000.pth` | 30000 步训练，推荐使用 |
| 中间模型 | `gs_output/checkpoint_7000.pth` | 7000 步中间 checkpoint |

## 文件结构

```
object_A/
├── object_A.mp4              # 输入: 环绕物体的视频 (~15秒, 1280×720)
├── README.md                 # 本文件
├── extract_frames.py         # 从视频提取帧 (每 1 帧取 1 帧)
├── run_colmap.py             # COLMAP SfM 位姿估计 (GPU 加速)
├── train_3dgs.py             # 3DGS 训练 (bonsai-style, gsplat 后端)
├── run_all.sh                # 一键运行脚本
├── frames/                   # [生成] 提取的视频帧 (~298帧)
├── colmap_output/            # [生成] COLMAP 输出
│   ├── images_resized/       # 训练图像 (resize 到 max 800px)
│   ├── images -> images_resized/  # 软链接 (3DGS 需要 images 目录)
│   ├── sparse/0/             # 相机位姿 (cameras.bin, images.bin, points3D.bin)
│   └── database.db           # COLMAP 特征匹配数据库
├── gs_output/                # [生成] 训练好的 3DGS checkpoint
│   ├── checkpoint_30000.pth  # 最终模型 (30000步)
│   └── checkpoint_7000.pth   # 中间模型 (7000步)
└── swanlog/                  # [生成] SwanLab 训练日志
```

## 环境要求

### 系统环境
- Python 3.10+
- CUDA 12.8+
- GPU (推荐 RTX 5070 Ti / 16GB VRAM)
- COLMAP (系统级 SfM 工具)

### Python 依赖

```bash
pip install torch torchvision torchaudio
pip install gsplat nerfacc
pip install opencv-python numpy scipy
pip install swanlab omegaconf
pip install plyfile
```

### COLMAP 安装

```bash
# Ubuntu/Debian
sudo apt install colmap

# 或使用 conda
conda install -c conda-forge colmap
```

## 运行命令

```bash
cd object_A
bash run_all.sh
```

### 分步运行

```bash
cd object_A

# Step 1: 提取帧 (每 10 帧取 1 帧)
python extract_frames.py --video object_A.mp4 --output frames --interval 10

# Step 2: COLMAP SfM 位姿估计
python run_colmap.py --image_dir frames --output_dir colmap_output

# Step 3: 准备 images 目录
ln -sf images_resized colmap_output/images

# Step 4: 3DGS 训练 (30000 步)
python train_3dgs.py -s colmap_output -m gs_output -i 30000
```

## 训练配置 (最终实验)

| 参数 | 值 | 说明 |
|------|-----|------|
| 训练步数 | 30,000 | bonsai-style 推荐 |
| 帧提取间隔 | 每 1 帧取 1 帧 | 约 298 帧输入 |
| 训练相机 | 约 261 张 | LLFF 8-fold 划分后 |
| 测试相机 | 约 37 张 | 每 8 张取 1 张 |
| 损失函数 | L1 + SSIM (λ=0.2) | bonsai-style |
| 3DGS 后端 | gsplat | 兼容 PyTorch 2.11 |
| 球谐阶数 | 3 | SH degree |

## 技术原理

1. **视频帧提取**: 从 object_A.mp4 中以固定间隔 (每1帧) 提取多视角帧，共 298 帧
2. **COLMAP SfM**: GPU 加速 SIFT 特征提取 + Sequential 匹配 + 稀疏重建
3. **3DGS (bonsai-style)**: LLFF 验证集划分 + L1+SSIM 损失 + 随机背景增强 + gsplat 后端