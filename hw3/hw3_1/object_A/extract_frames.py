"""
从 object_A.mp4 视频中提取多视角帧，用于 COLMAP 位姿估计。
"""
import os
import cv2
import argparse

def extract_frames(video_path: str, output_dir: str, interval: int = 10):
    """以固定帧间隔从视频中提取帧"""
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"视频: {video_path}")
    print(f"总帧数: {total_frames}, FPS: {fps:.2f}, 提取间隔: 每 {interval} 帧")

    count = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % interval == 0:
            out_path = os.path.join(output_dir, f"frame_{saved:04d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        count += 1

    cap.release()
    print(f"提取完成: 共 {saved} 帧, 保存到 {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="object_A.mp4")
    parser.add_argument("--output", default="frames")
    parser.add_argument("--interval", type=int, default=10)
    args = parser.parse_args()
    extract_frames(args.video, args.output, args.interval)