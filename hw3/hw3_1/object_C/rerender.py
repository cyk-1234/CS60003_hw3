"""仅做 NeRF 渲染：使用 best_nerf.pth，调用 retrain_nerf.py 的 render_view。"""
import os, sys
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from retrain_nerf import TinyNeRF, DEVICE, render_view, NUM_VIEWS, H, W, focal

OUTPUT_DIR = os.path.join(HERE, "outputs/object_C")
RENDER_DIR = os.path.join(OUTPUT_DIR, "renders")
os.makedirs(RENDER_DIR, exist_ok=True)

# 加载模型权重
weights_path = os.path.join(OUTPUT_DIR, "best_nerf.pth")
model = TinyNeRF().to(DEVICE)
model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
model.eval()
print(f"Loaded weights: {weights_path}")

# 渲染验证视角（az=0,90,180,270）保存为 latest_* 以便比对
for az in [0, 90, 180, 270]:
    img = render_view(model, az)
    out = os.path.join(RENDER_DIR, f"final_az{az:+}.png")
    Image.fromarray(img).save(out)
    print(f"saved {out}")

# 24 个完整视角
for i in range(NUM_VIEWS):
    az = int((360.0 / NUM_VIEWS) * i)
    img = render_view(model, az)
    out = os.path.join(RENDER_DIR, f"final_az{az:+}.png")
    Image.fromarray(img).save(out)

print("Done.")
