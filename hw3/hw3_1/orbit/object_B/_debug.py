"""Diagnose: why the object isn't visible in orbit video?"""
import numpy as np
import math
import cv2

ply_path = 'object_b_points.ply'
with open(ply_path, 'rb') as f:
    header_lines = []
    n_vert = 0
    while True:
        line = f.readline().strip()
        header_lines.append(line)
        if line.startswith(b'element vertex'):
            n_vert = int(line.split()[-1])
        if line == b'end_header':
            break
    data = np.fromfile(f, dtype=np.uint8)
    bytes_per = 15  # 12 bytes float32 xyz + 3 bytes uint8 rgb
    n = n_vert
    arr = data[:n*bytes_per].reshape(n, bytes_per)
    xyz = arr[:, :12].view(np.float32).reshape(n, 3)
    rgb = arr[:, 12:15].astype(np.float64)

print(f'Points: {n}')
print(f'bbox min: {xyz.min(axis=0)}')
print(f'bbox max: {xyz.max(axis=0)}')
print(f'diameter: {xyz.max(axis=0) - xyz.min(axis=0)}')
print(f'color mean: {rgb.mean(axis=0)}, std: {rgb.std(axis=0)}')

# Camera
WIDTH, HEIGHT = 960, 720
bbox_size = xyz.max(axis=0) - xyz.min(axis=0)
object_radius = float(np.linalg.norm(bbox_size) / 2.0)
cam_radius = object_radius * 1.6
fov_deg = 90.0
focal = 0.5 * WIDTH / math.tan(math.radians(fov_deg/2))
print(f'object_radius: {object_radius:.2f}, cam_radius: {cam_radius:.2f}, focal: {focal:.1f}')

# Render frame
pts_w = xyz.astype(np.float64)
cam_pos = np.array([cam_radius, 0.0, 0.0], dtype=np.float64)
fwd = -cam_pos / np.linalg.norm(cam_pos)
world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
right = np.cross(world_up, fwd); right /= np.linalg.norm(right)
cup = np.cross(fwd, right)

rel = pts_w - cam_pos
cam_x = rel @ right
cam_y = rel @ cup
cam_z = rel @ (-fwd)

valid = cam_z > 0.05
inv_z = np.where(valid, 1.0 / cam_z, 0.0)
u = WIDTH/2 + focal * cam_x * inv_z
v = HEIGHT/2 + focal * cam_y * inv_z

in_img = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT) & valid
print(f'\nIn-image points: {in_img.sum()} / {len(pts_w)}')
if in_img.any():
    u_sel = u[in_img]; v_sel = v[in_img]
    print(f'u range: [{u_sel.min():.1f}, {u_sel.max():.1f}] (WIDTH={WIDTH})')
    print(f'v range: [{v_sel.min():.1f}, {v_sel.max():.1f}] (HEIGHT={HEIGHT})')

    # Check color of points in a small bbox
    colors_sel = rgb[in_img]
    # Convert to BGR uint8
    bgr_u8 = colors_sel[:, ::-1].astype(np.uint8)
    # Direct scatter on full-sized image
    img = np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)
    iu = np.clip(np.floor(u_sel).astype(np.int32), 0, WIDTH-1)
    iv = np.clip(np.floor(v_sel).astype(np.int32), 0, HEIGHT-1)
    img[iv, iu] = bgr_u8
    # Count where we drew
    drawn = (img.sum(axis=2) > 40*3).sum()
    print(f'Direct scatter pixels drawn: {drawn}')

    cv2.imwrite('_debug_scatter.png', img)

    # With dilate
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    mask_img = (img.min(axis=2) > 40).astype(np.uint8)  # actually drawn
    # Actually check color of drawn pixels - are they just black?
    drawn_pixels = img[img.sum(axis=2) > 40*3]
    print(f'Drawn pixel color mean: {drawn_pixels.mean(axis=0) if len(drawn_pixels) else "none"}')

    img_dilated = cv2.dilate(img, dilate_kernel)
    cv2.imwrite('_debug_dilated.png', img_dilated.astype(np.uint8))
    print(f'Dilated output: {img_dilated.shape}, max pixel val: {img_dilated.max()}')
