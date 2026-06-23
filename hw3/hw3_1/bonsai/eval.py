"""Evaluate trained 3DGS model: PSNR, SSIM, LPIPS"""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import lpips
import json
import numpy as np
from tqdm import tqdm
from argparse import ArgumentParser

from scene import GaussianModel
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, qvec2rotmat
from utils.graphics_utils import getWorld2View2, focal2fov
from gaussian_renderer import render
from scene.cameras import Camera
from utils.loss_utils import ssim
from utils.image_utils import psnr
from arguments import ModelParams, PipelineParams

torch.cuda.set_device(torch.device("cuda:0"))
# Don't preload images to GPU
torch.cuda.empty_cache()

# Setup args
parser = ArgumentParser(description="Evaluation script")
lp = ModelParams(parser)
pp = PipelineParams(parser)
args = parser.parse_args([
    "--source_path", "../360_v2/bonsai",
    "--model_path", "./output",
    "--eval",
    "--resolution", "1",
])
lp = lp.extract(args)
pp = pp.extract(args)

# Load COLMAP data
scene_path = lp.source_path
cam_extrinsics = read_extrinsics_binary(os.path.join(scene_path, "sparse/0/images.bin"))
cam_intrinsics = read_intrinsics_binary(os.path.join(scene_path, "sparse/0/cameras.bin"))

# LLFF split
cam_names = sorted([cam_extrinsics[c].name for c in cam_extrinsics])
test_names = set(name for idx, name in enumerate(cam_names) if idx % 8 == 0)

# Load model
gaussians = GaussianModel(lp.sh_degree)
gaussians.load_ply(os.path.join(lp.model_path, "point_cloud", "iteration_100000", "point_cloud.ply"))

bg_color = [0, 0, 0] if not lp.white_background else [1, 1, 1]
background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
# LPIPS on CPU to save GPU memory
lpips_fn = lpips.LPIPS(net='vgg')

def load_camera_with_image(extr, intr, resolution_scale=1.0):
    """Load camera with image, evaluate, then free image memory"""
    R = np.transpose(qvec2rotmat(extr.qvec))
    T = np.array(extr.tvec)

    if intr.model in ("SIMPLE_PINHOLE", "PINHOLE"):
        fx = intr.params[0]
        fy = intr.params[1] if intr.model == "PINHOLE" else fx
        FovY = focal2fov(fy, intr.height)
        FovX = focal2fov(fx, intr.width)

    from PIL import Image
    image = Image.open(os.path.join(scene_path, "images", extr.name))
    scale = resolution_scale if isinstance(resolution_scale, (int, float)) else 1.0
    new_w, new_h = int(image.width * scale), int(image.height * scale)
    if new_w != image.width:
        image = image.resize((new_w, new_h))
    resolution = (new_w, new_h)

    return Camera(
        resolution=resolution, colmap_id=intr.id, R=R, T=T,
        FoVx=FovX, FoVy=FovY,
        depth_params=None, image=image, invdepthmap=None,
        image_name=extr.name, uid=intr.id,
        data_device="cuda",
    )

def evaluate(name, is_test):
    ssim_list, psnr_list, lpips_list = [], [], []

    cams = [(k, v) for k, v in cam_extrinsics.items()
            if (v.name in test_names) == is_test]
    cams.sort(key=lambda x: x[1].name)

    for cam_id, extr in tqdm(cams, desc=f"Evaluating {name}"):
        intr = cam_intrinsics[extr.camera_id]
        cam = load_camera_with_image(extr, intr)
        gt = cam.original_image.cuda()
        gt = torch.clamp(gt, 0.0, 1.0)

        with torch.no_grad():
            render_pkg = render(cam, gaussians, pp, background)
        img = render_pkg["render"]
        img = torch.clamp(img, 0.0, 1.0)

        if img.shape != gt.shape:
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0), size=gt.shape[1:3], mode='bilinear'
            ).squeeze(0)

        # Move to CPU for metric computation to save GPU memory
        img_cpu = img.detach().cpu()
        gt_cpu = gt.detach().cpu()
        del img, gt, render_pkg, cam
        torch.cuda.empty_cache()

        ssim_list.append(ssim(img_cpu.unsqueeze(0), gt_cpu.unsqueeze(0)).item())
        psnr_list.append(psnr(img_cpu.unsqueeze(0), gt_cpu.unsqueeze(0)).item())
        lpips_list.append(lpips_fn(img_cpu.unsqueeze(0), gt_cpu.unsqueeze(0)).item())
        del img_cpu, gt_cpu

    ssim_m, psnr_m, lpip_m = [sum(l)/len(l) for l in (ssim_list, psnr_list, lpips_list)]
    print(f"\n  [{name}set]")
    print(f"  SSIM : {ssim_m:>12.7f}")
    print(f"  PSNR : {psnr_m:>12.7f}")
    print(f"  LPIPS: {lpip_m:>12.7f}")
    return {"SSIM": ssim_m, "PSNR": psnr_m, "LPIPS": lpip_m}

train_result = evaluate("Train", False)
test_result = evaluate("Test", True)

results = {"Train": train_result, "Test": test_result}
with open(os.path.join(lp.model_path, "evaluation.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {os.path.join(lp.model_path, 'evaluation.json')}")