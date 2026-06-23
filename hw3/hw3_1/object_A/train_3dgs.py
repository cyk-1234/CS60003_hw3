"""
Object A: 3D Gaussian Splatting 训练 (bonsai-style)
====================================================
借鉴 bonsai 代码:
- LLFF 8-fold 验证集划分
- L1+SSIM 损失 (lambda_dssim=0.2)
- 随机背景增强
- 完整 PSNR 评估

使用 gaussian_splatting 库的 prepare API 进行数据和模型初始化。
"""
import os
import sys
import math
import torch
import numpy as np
import swanlab
from random import randint
from tqdm import tqdm

# 添加 bonsai 路径以使用其工具函数
sys.path.insert(0, "/home/yunkechai/桌面/hw3/hw3_1/bonsai")

from gaussian_splatting.prepare import prepare_dataset, prepare_gaussians, prepare_trainer
from utils.loss_utils import l1_loss, ssim


def psnr(img1, img2):
    """计算 PSNR (借鉴 bonsai/utils/image_utils.py)"""
    mse = (((img1 - img2)) ** 2).reshape(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def train(source_path, output_path, iterations=50000, test_iterations=None):
    if test_iterations is None:
        # 密集采样: 每 150 步验证一次 PSNR (~333 次)
        test_iterations = list(range(150, iterations + 1, 150))

    device = torch.device("cuda")
    os.makedirs(output_path, exist_ok=True)

    # 1. 准备数据集 (使用 gaussian_splatting 库)
    dataset = prepare_dataset(
        source=source_path,
        device=device,
        load_mask=False,
        load_depth=False,
    )

    # 获取所有相机
    all_cameras = dataset.cameras  # List[Camera]

    # LLFF 8-fold split: 每 8 张取 1 张作为测试集 (借鉴 bonsai)
    train_cameras = []
    test_cameras = []
    for idx, cam in enumerate(all_cameras):
        if idx % 8 == 0:
            test_cameras.append(cam)
        else:
            train_cameras.append(cam)

    print(f"训练相机: {len(train_cameras)}, 测试相机: {len(test_cameras)}")

    # 2. 准备高斯模型 (使用 gsplat 后端以兼容 PyTorch 2.11)
    gaussians = prepare_gaussians(
        sh_degree=3,
        source=source_path,
        device=device,
        backend="gsplat",
    )

    # 3. 准备训练器 (DensificationTrainer)
    # 借鉴 bonsai: 添加随机背景增强，防止过拟合到固定背景色
    trainer = prepare_trainer(
        gaussians=gaussians,
        dataset=dataset,
        mode="densify",
        configs={
            "lambda_dssim": 0.2,
            "bg_color": "random",  # 随机背景增强 (借鉴 bonsai)
        },
    )

    # SwanLab 初始化
    swanlab.init(
        project="object_A_3DGS",
        experiment_name="3dgs_bonsai_style",
        config={
            "iterations": iterations,
            "source_path": source_path,
            "lambda_dssim": 0.2,
            "train_cameras": len(train_cameras),
            "test_cameras": len(test_cameras),
        },
    )

    print(f"初始高斯点数: {gaussians._xyz.shape[0]}")

    # 训练循环
    viewpoint_stack = train_cameras.copy()
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(1, iterations + 1), desc="Training 3DGS")

    for iteration in range(1, iterations + 1):
        # 随机选择一个训练相机
        if not viewpoint_stack:
            viewpoint_stack = train_cameras.copy()
        rand_idx = randint(0, len(viewpoint_stack) - 1)
        camera = viewpoint_stack.pop(rand_idx)

        # 训练一步
        loss, out = trainer.step(camera)
        image = out["render"]

        with torch.no_grad():
            # 进度条
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}"})
                progress_bar.update(10)
            if iteration == iterations:
                progress_bar.close()

            # 日志
            if iteration % 100 == 0:
                gt_image = camera.ground_truth_image
                train_psnr = psnr(image.unsqueeze(0), gt_image.unsqueeze(0)).mean().item()
                swanlab.log({
                    "train/loss": loss.item(),
                    "train/psnr": train_psnr,
                    "train/num_gaussians": gaussians._xyz.shape[0],
                }, step=iteration)

        # 验证 (借鉴 bonsai 的 training_report)
        if iteration in test_iterations and len(test_cameras) > 0:
            torch.cuda.empty_cache()
            gaussians.eval()
            psnr_test = 0.0
            l1_test = 0.0
            # 输出单张效果图 (第一个测试视角，渲染+GT 并排)
            val_image = None
            with torch.no_grad():
                for idx, cam in enumerate(test_cameras):
                    out = gaussians(cam)
                    rendered = torch.clamp(out["render"], 0.0, 1.0)
                    gt = torch.clamp(cam.ground_truth_image, 0.0, 1.0)
                    psnr_test += psnr(rendered.unsqueeze(0), gt.unsqueeze(0)).mean().item()
                    l1_test += l1_loss(rendered, gt).mean().item()
                    if idx == 0:
                        val_image = swanlab.Image(
                            torch.cat([rendered, gt], dim=2),
                            caption=f"rendered_vs_gt_iter{iteration}"
                        )
            psnr_test /= len(test_cameras)
            l1_test /= len(test_cameras)
            gaussians.train()
            print(f"\n[ITER {iteration}] Val PSNR: {psnr_test:.4f}, Val L1: {l1_test:.6f}")
            swanlab.log({
                "val/psnr": psnr_test,
                "val/l1": l1_test,
                "val/rendered_vs_gt": val_image,
                "stats/total_points": gaussians._xyz.shape[0],
            }, step=iteration)
            torch.cuda.empty_cache()

        # 保存 checkpoint
        if iteration in [7000, 30000]:
            save_path = os.path.join(output_path, f"checkpoint_{iteration}.pth")
            torch.save({
                'iteration': iteration,
                'model': gaussians.state_dict(),
            }, save_path)
            print(f"\n[ITER {iteration}] Checkpoint saved: {save_path}")

    print("\nTraining complete!")
    swanlab.finish()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--source_path", default="colmap_output")
    parser.add_argument("-m", "--output_path", default="gs_output")
    parser.add_argument("-i", "--iterations", type=int, default=50000)
    args = parser.parse_args()
    train(args.source_path, args.output_path, args.iterations)