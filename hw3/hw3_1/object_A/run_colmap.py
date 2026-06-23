"""
运行 COLMAP SfM 流水线，从多视角图像中提取相机位姿。
输出可用于 3D Gaussian Splatting 的数据格式。
"""
import os
import sys
import struct
import subprocess
import argparse
import shutil


def run_command(cmd: str, desc: str = ""):
    """运行 shell 命令并打印状态"""
    if desc:
        print(f"[COLMAP] {desc}...")
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] returncode={result.returncode}")
        if result.stderr:
            print(f"  stderr: {result.stderr[-500:]}")
        sys.exit(1)
    if result.stdout:
        # 只打印最后几行
        lines = result.stdout.strip().split("\n")
        for line in lines[-3:]:
            print(f"  {line}")
    print(f"  [OK]")
    return result


def run_colmap_pipeline(image_dir: str, output_dir: str, quality: str = "low"):
    """
    运行完整的 COLMAP SfM 流水线：
    1. 特征提取 (feature_extractor)
    2. 特征匹配 (exhaustive_matcher 或 sequential_matcher)
    3. 稀疏重建 (mapper)
    4. 图像去畸变 (image_undistorter)
    """
    os.makedirs(output_dir, exist_ok=True)

    # 预处理: 缩小图像以加速 (max 800px)
    import glob
    processed_dir = os.path.join(output_dir, "images_resized")
    os.makedirs(processed_dir, exist_ok=True)
    import cv2
    max_size = 800
    for f in sorted(glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png"))):
        img = cv2.imread(f)
        h, w = img.shape[:2]
        scale = min(max_size / max(h, w), 1.0)
        if scale < 1.0:
            img = cv2.resize(img, (int(w*scale), int(h*scale)))
        cv2.imwrite(os.path.join(processed_dir, os.path.basename(f)), img)
    image_dir = processed_dir
    print(f"图像预处理完成，最大边长: {max_size}px")

    db_path = os.path.join(output_dir, "database.db")
    sparse_dir = os.path.join(output_dir, "sparse")
    dense_dir = os.path.join(output_dir, "dense")

    # 相机内参选项：使用 PINHOLE 模型 (更精确，3DGS 兼容)
    camera_params = (
        "--ImageReader.camera_model PINHOLE "
        "--ImageReader.single_camera 1 "
    )

    # 1. 特征提取 (使用 GPU 加速，提高特征质量)
    run_command(
        f"colmap feature_extractor "
        f"--database_path {db_path} "
        f"--image_path {image_dir} "
        f"{camera_params} "
        f"--SiftExtraction.use_gpu 1 "
        f"--SiftExtraction.max_image_size 2000 ",
        desc="特征提取"
    )

    # 2. 特征匹配 (根据帧数选择匹配策略)
    import glob
    num_images = len(glob.glob(os.path.join(image_dir, "*.jpg"))) + len(glob.glob(os.path.join(image_dir, "*.png")))
    if num_images > 50:
        # 多帧时使用 sequential matcher (视频帧是顺序的)
        run_command(
            f"colmap sequential_matcher "
            f"--database_path {db_path} "
            f"--SiftMatching.use_gpu 1 "
            f"--SequentialMatching.overlap 10 ",
            desc=f"特征匹配 (sequential, {num_images} 帧)"
        )
    else:
        run_command(
            f"colmap exhaustive_matcher "
            f"--database_path {db_path} "
            f"--SiftMatching.use_gpu 1 ",
            desc=f"特征匹配 (exhaustive, {num_images} 帧)"
        )

    # 3. 稀疏重建
    os.makedirs(sparse_dir, exist_ok=True)
    run_command(
        f"colmap mapper "
        f"--database_path {db_path} "
        f"--image_path {image_dir} "
        f"--output_path {sparse_dir} ",
        desc="稀疏重建"
    )

    # 4. 检查是否有多个模型，取最大的 (注册图像最多的)
    sparse_subdirs = sorted([
        d for d in os.listdir(sparse_dir)
        if os.path.isdir(os.path.join(sparse_dir, d)) and d.isdigit()
    ])
    if len(sparse_subdirs) > 1:
        # 找到注册图像最多的模型
        best_dir = None
        best_count = 0
        for d in sparse_subdirs:
            img_bin = os.path.join(sparse_dir, d, "images.bin")
            if os.path.exists(img_bin):
                with open(img_bin, "rb") as f:
                    n = struct.unpack("<Q", f.read(8))[0]
                if n > best_count:
                    best_count = n
                    best_dir = d
        if best_dir is None:
            best_dir = sparse_subdirs[-1]
        print(f"  检测到 {len(sparse_subdirs)} 个重建模型，使用目录 {best_dir} (注册 {best_count} 图像)")
        # 将 best 目录重命名为 0，删除其他
        target_dir = os.path.join(sparse_dir, "0")
        if os.path.exists(target_dir) and best_dir != "0":
            shutil.rmtree(target_dir)
        if best_dir != "0":
            os.rename(os.path.join(sparse_dir, best_dir), target_dir)
        for d in sparse_subdirs:
            d_path = os.path.join(sparse_dir, d)
            if os.path.exists(d_path) and d != best_dir and d != "0":
                shutil.rmtree(d_path)
    elif len(sparse_subdirs) == 1 and sparse_subdirs[0] != "0":
        src = os.path.join(sparse_dir, sparse_subdirs[0])
        dst = os.path.join(sparse_dir, "0")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.rename(src, dst)

    # 5. 图像去畸变（可选，用于 MVS 但 3DGS 不需要）
    # 3DGS 直接从 sparse/0 读取，不需要 undistortion

    print(f"\n[COLMAP] SfM 流水线完成！")
    print(f"  稀疏模型: {os.path.join(sparse_dir, '0')}")
    print(f"  数据库: {db_path}")

    # 打印重建统计
    model_dir = os.path.join(sparse_dir, "0")
    if os.path.exists(model_dir):
        cameras_bin = os.path.join(model_dir, "cameras.bin")
        images_bin = os.path.join(model_dir, "images.bin")
        points3D_bin = os.path.join(model_dir, "points3D.bin")
        if os.path.exists(images_bin):
            with open(images_bin, "rb") as f:
                num_images = struct.unpack("<Q", f.read(8))[0]
            print(f"  注册图像数: {num_images}")
        if os.path.exists(points3D_bin):
            with open(points3D_bin, "rb") as f:
                num_points = struct.unpack("<Q", f.read(8))[0]
            print(f"  3D 点数: {num_points}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="COLMAP SfM 流水线")
    parser.add_argument("--image_dir", default="frames", help="输入图像目录")
    parser.add_argument("--output_dir", default="colmap_output", help="COLMAP 输出目录")
    parser.add_argument("--quality", default="low", choices=["low", "medium", "high"])
    args = parser.parse_args()

    run_colmap_pipeline(args.image_dir, args.output_dir, args.quality)