"""
Object A 背景高斯点修剪 + 环绕视频渲染
所有路径均以脚本所在目录（prune_and_render.py）为基准，因此可独立使用。
"""
import os, sys, math, time, subprocess
import numpy as np
import torch
from plyfile import PlyData, PlyElement

# 脚本所在目录 (所有相对路径都以此为基准)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1) 输入: 本目录下的 checkpoint
INPUT_CKPT = os.path.join(BASE_DIR, "checkpoint_30000.pth")

# 2) 输出: 本目录下的 output/
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
FRAMES_DIR = os.path.join(OUTPUT_DIR, "frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

PRUNED_CKPT = os.path.join(OUTPUT_DIR, "object_A_pruned.pth")
PRUNED_PLY = os.path.join(OUTPUT_DIR, "object_A_pruned.ply")
VIDEO_PATH = os.path.join(OUTPUT_DIR, "object_A_orbit.mp4")

# 3) LiteGS 依赖: 位于仓库根目录下的 LiteGS (相对于脚本上两级)
#    repo/
#        LiteGS/
#        orbit/
#            object_A/       <-- 本目录
LITEGS_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "..", "LiteGS"))
if os.path.isdir(LITEGS_DIR):
    sys.path.insert(0, LITEGS_DIR)
    sys.path.insert(0, os.path.join(LITEGS_DIR, "litegs", "submodules", "fused_ssim"))
    sys.path.insert(0, os.path.join(LITEGS_DIR, "litegs", "submodules", "fused_ssim",
                                    "build", "lib.linux-x86_64-cpython-310"))

SH_DEGREE = 3
OPACITY_THRESHOLD = 0.15
RADIAL_PERCENTILE = 90
RADIAL_MIN = 10.0
EXTRA_MARGIN = 1.2


def load_and_prune():
    print("=" * 60)
    print("[1/3] 加载 checkpoint 并分析/修剪")
    print("=" * 60)
    print("  输入:", INPUT_CKPT)
    ckpt = torch.load(INPUT_CKPT, map_location="cpu")
    sd = ckpt["model"]

    xyz = sd["_xyz"].numpy()
    fdc = sd["_features_dc"].numpy()
    frest = sd["_features_rest"].numpy()
    op_raw = sd["_opacity"].numpy()
    sc = sd["_scaling"].numpy()
    rot = sd["_rotation"].numpy()

    N = len(xyz)
    print("  原始高斯点数量:", N)

    op = 1.0 / (1.0 + np.exp(-op_raw.flatten()))
    op_mask = op > OPACITY_THRESHOLD

    # --- 通过蓝白色高斯点定位鼠标中心
    # fdc 形状 (N, 1, 3), 颜色  = 0.5 + SH_C0 * fdc
    SH_C0 = 0.28209479177387814
    rgb = 0.5 + fdc[:, 0, :] * SH_C0  # (N, 3)
    brightness = rgb.mean(axis=1)
    blue_vs_red = rgb[:, 2] - rgb[:, 0]

    bw_mask = op_mask & (brightness > 0.7) & (blue_vs_red > 0.05)
    print("  蓝白色高亮点数:", int(bw_mask.sum()))

    if bw_mask.sum() > 0:
        mouse_center = xyz[bw_mask].mean(axis=0)
        for it in range(5):
            dist = np.linalg.norm(xyz - mouse_center, axis=1)
            cur = bw_mask & (dist < 2.5)
            if cur.sum() < 50:
                break
            mouse_center = xyz[cur].mean(axis=0)
            bw_mask = cur
    else:
        mouse_center = xyz[op_mask].mean(axis=0)
    print("  鼠标中心: [{:.3f}, {:.3f}, {:.3f}]".format(
        mouse_center[0], mouse_center[1], mouse_center[2]))

    # --- 以鼠标中心为球心, 用较小的半径做过滤
    if bw_mask.sum() > 0:
        mouse_r = float(np.percentile(
            np.linalg.norm(xyz[bw_mask] - mouse_center, axis=1), 95))
    else:
        mouse_r = 2.5
    mouse_r = max(mouse_r, 2.0)
    print("  鼠标半径: {:.3f}".format(mouse_r))

    dist = np.linalg.norm(xyz - mouse_center, axis=1)
    keep = (op > OPACITY_THRESHOLD) & (dist < mouse_r)

    kept = int(keep.sum())
    print("  保留: {} / {}  ({:.1f}%)".format(kept, N, 100.0*kept/N))

    return {
        "xyz": xyz[keep].astype(np.float32),
        "fdc": fdc[keep].astype(np.float32),
        "frest": frest[keep].astype(np.float32),
        "op": op_raw[keep].astype(np.float32),
        "sc": sc[keep].astype(np.float32),
        "rot": rot[keep].astype(np.float32),
        "center": mouse_center.astype(np.float32),
    }


def save_pruned(d):
    print("")
    print("=" * 60)
    print("[2/3] 保存修剪后的模型")
    print("=" * 60)

    new_sd = {
        "_xyz": torch.from_numpy(d["xyz"]),
        "_features_dc": torch.from_numpy(d["fdc"]),
        "_features_rest": torch.from_numpy(d["frest"]),
        "_opacity": torch.from_numpy(d["op"]),
        "_scaling": torch.from_numpy(d["sc"]),
        "_rotation": torch.from_numpy(d["rot"]),
    }
    torch.save({"model": new_sd}, PRUNED_CKPT)
    print("  Checkpoint: {}  ({} points)".format(PRUNED_CKPT, len(d["xyz"])))

    xyz, sc, rot = d["xyz"], d["sc"], d["rot"]
    sh0 = d["fdc"].transpose(0, 2, 1)
    shr = d["frest"].transpose(0, 2, 1)
    op = d["op"]
    n = xyz.shape[0]
    sh0_flat = sh0.reshape(n, 3)
    shr_flat = shr.reshape(n, -1)

    dt = [("x","f4"),("y","f4"),("z","f4"),("nx","f4"),("ny","f4"),("nz","f4")]
    for i in range(3): dt.append(("f_dc_{}".format(i), "f4"))
    for i in range(shr_flat.shape[1]): dt.append(("f_rest_{}".format(i), "f4"))
    dt.append(("opacity","f4"))
    for i in range(3): dt.append(("scale_{}".format(i), "f4"))
    for i in range(4): dt.append(("rot_{}".format(i), "f4"))

    elem = np.empty(n, dtype=dt)
    attrs = np.concatenate([xyz, np.zeros_like(xyz), sh0_flat, shr_flat,
                             op, sc, rot], axis=1)
    elem[:] = list(map(tuple, attrs))
    PlyData([PlyElement.describe(elem, "vertex")]).write(PRUNED_PLY)
    print("  PLY:        {}  ({} points)".format(PRUNED_PLY, n))
    return d["center"]


def build_camera(cam_pos, target, w, h, fovy_deg=50.0):
    fovy = math.radians(fovy_deg)
    fy = h / (2.0 * math.tan(fovy / 2.0))
    fovx = 2.0 * math.atan(w / (2.0 * fy))
    P = np.zeros((4,4), dtype=np.float32)
    P[0,0] = 1.0/math.tan(fovx/2.0)
    P[1,1] = 1.0/math.tan(fovy/2.0)
    P[2,2] = 1.0
    P[2,3] = 0.01
    P[3,2] = -1.0

    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    up = np.array([0.0,1.0,0.0], dtype=np.float32)
    right = np.cross(up, forward); right = right/np.linalg.norm(right)
    up_new = np.cross(forward, right)
    R = np.stack([right, up_new, forward], axis=0)
    t = -R @ cam_pos
    V = np.zeros((4,4), dtype=np.float32)
    V[:3,:3] = R.T
    V[3,:3] = t
    V[3,3] = 1.0
    return V, P


def encode_video(n_frames, fps):
    print("  合成视频 ...")
    cmd = ["ffmpeg","-y","-framerate",str(fps),
           "-i",os.path.join(FRAMES_DIR,"%05d.png"),
           "-c:v","libx264","-pix_fmt","yuv420p","-crf","20",VIDEO_PATH]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        subprocess.run(["ffmpeg","-y","-framerate",str(fps),
                    "-i",os.path.join(FRAMES_DIR,"%05d.png"),
                    "-c:v","mpeg4","-q:v","5",VIDEO_PATH])
    if os.path.exists(VIDEO_PATH):
        print("  视频: {}  ({:.2f} MB)".format(VIDEO_PATH, os.path.getsize(VIDEO_PATH)/1024/1024))


def render_orbit_litegs(center):
    print("")
    print("=" * 60)
    print("[3/3] 环绕视频渲染 (LiteGS)")
    print("=" * 60)

    litegs_path = LITEGS_DIR
    sys.path.insert(0, litegs_path)
    sys.path.insert(0, os.path.join(litegs_path,"litegs","submodules","fused_ssim"))
    sys.path.insert(0, os.path.join(litegs_path,"litegs","submodules","fused_ssim",
                                    "build","lib.linux-x86_64-cpython-310"))
    import cv2
    import litegs, litegs.config, litegs.render

    xyz, sc, rot, sh0, shr, op = litegs.io_manager.load_ply(PRUNED_PLY, SH_DEGREE)
    print("  已加载 {} 个高斯点".format(xyz.shape[1]))

    xyz_t = torch.Tensor(xyz).cuda()
    sc_t = torch.Tensor(sc).cuda()
    rot_t = torch.Tensor(rot).cuda()
    sh0_t = torch.Tensor(sh0).cuda()
    shr_t = torch.Tensor(shr).cuda()
    op_t = torch.Tensor(op).cuda()

    data_xyz = xyz_t.detach().cpu().numpy().reshape(-1,3)
    span = np.max(np.abs(data_xyz - center), axis=0)
    object_radius = float(np.linalg.norm(span))
    cam_radius = max(object_radius * 2.5, 15.0)
    print("  对象半径 ≈ {:.2f}, 相机半径 = {:.2f}".format(object_radius, cam_radius))

    W, H = 960, 720
    N_FRAMES = 120
    FPS = 30
    _, _, pp, dp = litegs.config.get_default_arg()
    pp.cluster_size = 0  # 禁用聚类, 直接在全点上做 frustum culling
    cluster_origin = None
    cluster_extend = None

    t0 = time.time()
    with torch.no_grad():
        for fi in range(N_FRAMES):
            angle = 2.0 * math.pi * fi / N_FRAMES
            cam_pos = np.array([
                center[0] + cam_radius * math.cos(angle),
                center[1],
                center[2] + cam_radius * math.sin(angle),
            ], dtype=np.float32)
            # 相机朝向: 从 cam_pos 看向 center, up = (0,1,0)
            forward = center - cam_pos
            forward = forward / np.linalg.norm(forward)
            world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            right = np.cross(forward, world_up)
            right = right / np.linalg.norm(right)
            up_new = np.cross(right, forward)
            R = np.stack([right, up_new, forward], axis=0).astype(np.float32)
            t_cam = (-R @ cam_pos).astype(np.float32)
            view_m = litegs.utils.get_view_matrix(R, t_cam)  # [4,4]

            fovy = math.radians(50.0)
            focal_y = H / (2.0 * math.tan(fovy / 2.0))
            fovx = 2.0 * math.atan(W / (2.0 * focal_y))
            proj_m = litegs.utils.get_project_matrix(0.01, 1000.0, fovx, fovy).astype(np.float32)

            # LiteGS 的 fused CUDA kernel 期望列主序 (column-major) 的 view/proj 矩阵
            # numpy 默认返回行主序, 需要转置后再构造 tensor
            view_t = torch.from_numpy(view_m.T.copy()).unsqueeze(0).cuda()
            proj_t = torch.from_numpy(proj_m.T.copy()).unsqueeze(0).cuda()

            # frustum culling: viewproj_to_frustumplane 使用行主序 view*proj 矩阵
            vp_row = (view_m @ proj_m)[None, ...]
            frustum_t = torch.from_numpy(vp_row.copy()).cuda()

            _,_,cx,cs,crot,csh,cop = litegs.render.render_preprocess(
                cluster_origin, cluster_extend, frustum_t, view_t,
                xyz_t, sc_t, rot_t, sh0_t, shr_t, op_t,
                None, None, pp, SH_DEGREE
            )
            img,_,_,_,_ = litegs.render.render(
                view_t, proj_t, cx, cs, crot, csh, cop,
                None, None, None, SH_DEGREE, (H, W), pp
            )
            img_np = img.detach().cpu()[0].permute(1,2,0).numpy()
            img_np = np.clip(img_np, 0.0, 1.0)
            img_bgr = cv2.cvtColor((img_np*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(FRAMES_DIR, "{:05d}.png".format(fi)), img_bgr)

            if (fi+1) % 20 == 0 or fi == 0:
                print("    已渲染 {}/{}  ({:.1f}s)".format(fi+1, N_FRAMES, time.time()-t0))

    print("  渲染完成 ({:.1f}s)".format(time.time()-t0))
    encode_video(N_FRAMES, FPS)


def render_orbit_open3d(center):
    print("")
    print("=" * 60)
    print("[3/3 fallback] Open3D 点云轨道视频")
    print("=" * 60)
    import cv2
    import open3d as o3d

    plydata = PlyData.read(PRUNED_PLY)
    xyz = np.stack([np.asarray(plydata.elements[0]["x"]),
                    np.asarray(plydata.elements[0]["y"]),
                    np.asarray(plydata.elements[0]["z"])], axis=1).astype(np.float64)
    f_dc = np.stack([np.asarray(plydata.elements[0]["f_dc_0"]),
                     np.asarray(plydata.elements[0]["f_dc_1"]),
                     np.asarray(plydata.elements[0]["f_dc_2"])], axis=1)
    rgb = np.clip(0.5 + f_dc * 0.28209479177387814, 0.0, 1.0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)

    W, H = 960, 720
    N_FRAMES = 120
    FPS = 30
    span = np.max(np.abs(xyz - center), axis=0)
    object_radius = float(np.linalg.norm(span))
    cam_radius = max(object_radius * 2.5, 15.0)

    renderer = o3d.visualization.rendering.OffscreenRenderer(W, H)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = 3.0
    renderer.scene.add_geometry("points", pcd, mat)
    renderer.scene.set_background([0.05, 0.05, 0.07, 1.0])

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(VIDEO_PATH, fourcc, FPS, (W, H))

    t0 = time.time()
    for fi in range(N_FRAMES):
        angle = 2.0 * math.pi * fi / N_FRAMES
        cam_pos = [center[0] + cam_radius*math.cos(angle),
                   center[1],
                   center[2] + cam_radius*math.sin(angle)]
        renderer.setup_camera(60.0, list(center), cam_pos, [0.0,1.0,0.0])
        img = np.asarray(renderer.render_to_image())
        video.write(img[:,:,::-1].copy())
        if (fi+1) % 20 == 0 or fi == 0:
            print("    已渲染 {}/{}  ({:.1f}s)".format(fi+1, N_FRAMES, time.time()-t0))
    video.release()
    print("  完成 ({:.1f}s), 视频: {}  ({:.2f} MB)".format(time.time()-t0, VIDEO_PATH, os.path.getsize(VIDEO_PATH)/1024/1024))


def main():
    d = load_and_prune()
    center = save_pruned(d)

    try:
        render_orbit_litegs(center)
    except Exception as e:
        print("")
        print("  [warn] LiteGS 渲染失败 ({}), 回退到 Open3D".format(e))
        try:
            render_orbit_open3d(center)
        except Exception as e2:
            print("  [error] 回退方案也失败: {}".format(e2))

    print("")
    print("=" * 60)
    print("全部完成!")
    print("  修剪后模型:", PRUNED_CKPT)
    print("  修剪后 PLY: ", PRUNED_PLY)
    print("  环绕视频:   ", VIDEO_PATH)
    print("=" * 60)


if __name__ == "__main__":
    main()
