#!/bin/bash
# ============================================================
# Object A: 真实多视角 3DGS 重建流水线 (bonsai-style)
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON=python3.10

echo "=============================================="
echo "Object A: 3DGS 多视角重建流水线"
echo "=============================================="

# Step 1: 从视频提取帧
echo ""
echo "[Step 1/3] 从 MP4 视频提取帧..."
$PYTHON extract_frames.py --video object_A.mp4 --output frames --interval 10

# Step 2: 运行 COLMAP SfM 流水线
echo ""
echo "[Step 2/3] 运行 COLMAP SfM 流水线..."
$PYTHON run_colmap.py --image_dir frames --output_dir colmap_output

# Step 3: 确保 images 目录存在 (COLMAP 输出是 images_resized)
echo ""
echo "[Step 3/3] 准备数据并开始 3DGS 训练..."
if [ ! -d colmap_output/images ]; then
    ln -sf images_resized colmap_output/images
fi

# 3DGS 训练 (bonsai-style)
$PYTHON train_3dgs.py \
    -s colmap_output \
    -m gs_output \
    -i 30000

echo ""
echo "=============================================="
echo "Object A 流水线完成！"
echo "输出: gs_output/"
echo "SwanLab: https://swanlab.cn"
echo "=============================================="