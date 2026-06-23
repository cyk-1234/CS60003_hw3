#!/usr/bin/env python3
"""
改进的 CALVIN v2.1 数据集加载器 - 支持单一和多环境
"""

import os
import torch
import numpy as np
import pandas as pd
import cv2
try:
    import av
    AV_AVAILABLE = True
except ImportError:
    AV_AVAILABLE = False
import contextlib
import io
import logging
# 尝试抑制 OpenCV/FFmpeg 的过多日志（如果可用）
try:
    if hasattr(cv2, 'utils') and hasattr(cv2.utils, 'logging'):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.ERROR)
except Exception:
    pass
# 如果 PyAV 可用，尝试将其日志级别设为 ERROR 以减少底层 ffmpeg 输出
if AV_AVAILABLE:
    try:
        # av.logging may exist; set to ERROR
        if hasattr(av, 'logging') and hasattr(av.logging, 'set_level'):
            try:
                av.logging.set_level(av.logging.ERROR)
            except Exception:
                # fallback: try symbolic name
                try:
                    av.logging.set_level('ERROR')
                except Exception:
                    pass
    except Exception:
        pass
from pathlib import Path
from torch.utils.data import Dataset, ConcatDataset
from torchvision import transforms
from typing import List, Dict, Tuple, Optional
import json


class CalvinV21Dataset(Dataset):
    """
    CALVIN v2.1 格式数据集加载器
    支持多个环境的数据混合
    """
    
    def __init__(
        self, 
        root_dir: str,
        cameras: List[str] = None,
        image_size: Tuple[int, int] = (224, 224),
        action_chunk_size: int = 10,
        normalize_stats: Optional[Dict] = None,
    ):
        """
        Args:
            root_dir: 数据集根目录
            cameras: 摄像头名称列表
            image_size: 图像大小
            action_chunk_size: 动作分块大小
            normalize_stats: 归一化统计信息
        """
        self.root = Path(root_dir)
        self.cameras = cameras or ["image", "wrist_image"]
        self.image_size = image_size
        self.action_chunk_size = action_chunk_size
        self.normalize_stats = normalize_stats

        # 加载元数据
        self._load_metadata()
        
        # 优化：直接使用Tensor变换，避免PIL转换开销
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size, antialias=True),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 视频文件缓存 - 每个worker独立缓存
        self.video_cache = {}
        # 帧缓存：缓存最近读取的帧，避免重复解码
        self.frame_cache = {}
        self.max_cache_size = 1000
        
    def _load_metadata(self):
        """加载数据集元数据"""
        # 读取 episodes 信息
        episodes_path = self.root / "meta" / "episodes.jsonl"
        self.episodes = []
        with open(episodes_path) as f:
            for line in f:
                self.episodes.append(json.loads(line))
        
        # 读取任务信息
        tasks_path = self.root / "meta" / "tasks.jsonl"
        self.tasks = []
        with open(tasks_path) as f:
            for line in f:
                self.tasks.append(json.loads(line))
        
        # 建立帧索引 - 考虑动作分块
        self.frame_index = []  # (episode_index, frame_index)
        for ep in self.episodes:
            ep_idx = ep["episode_index"]
            length = ep["length"]
            # 只保留能够形成完整动作分块的帧
            for f in range(length - self.action_chunk_size + 1):
                self.frame_index.append((ep_idx, f))
        
        # 建立 episode 到 parquet 文件的映射
        self.episode_to_parquet = {}
        data_dir = self.root / "data"
        for pf in data_dir.glob("chunk-*/episode_*.parquet"):
            ep_num = int(pf.stem.split('_')[1])
            self.episode_to_parquet[ep_num] = pf
        
        self.video_base = self.root / "videos"
        # 尝试读取 info.json 中的视频编码信息（用于回退或静默处理）
        info_path = self.root / "meta" / "info.json"
        self.video_codec = None
        if info_path.exists():
            try:
                with open(info_path) as f:
                    info = json.load(f)
                    # 从 features 中读取视频编码信息
                    if "features" in info:
                        for feat_name, feat_info in info["features"].items():
                            if "info" in feat_info and "video.codec" in feat_info["info"]:
                                self.video_codec = feat_info["info"]["video.codec"]
                                break
                    # 有些数据集把 codec 信息放在根级别
                    if self.video_codec is None:
                        self.video_codec = info.get("video.codec", None)
            except Exception:
                self.video_codec = None
        
    def __len__(self):
        return len(self.frame_index)
    
    def __getitem__(self, idx):
        ep_idx, frame_idx = self.frame_index[idx]
        
        # 读取 parquet 文件获取动作和状态
        parquet_path = self.episode_to_parquet[ep_idx]
        df = pd.read_parquet(parquet_path)
        
        # 收集动作块
        action_chunk = []
        for i in range(self.action_chunk_size):
            row = df.iloc[frame_idx + i]
            action = row["action"].astype(np.float32)
            action_chunk.append(action)
        
        action_chunk = np.array(action_chunk)  # Shape: (chunk_size, action_dim)
        
        # 读取当前帧的状态
        current_row = df.iloc[frame_idx]
        state = current_row.get("observation.state", None)
        if state is not None:
            state = state.astype(np.float32)
        
        # 读取所有摄像头的当前帧图像
        images = {}
        for cam in self.cameras:
            video_path = self._get_video_path(ep_idx, cam)
            frame = self._read_video_frame(video_path, frame_idx)
            # 转换为Tensor (H, W, C) -> (C, H, W) 并归一化到 [0, 1]
            frame_tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            images[cam] = self.transform(frame_tensor)
        
        # 构造观测字典
        observation = {
            f"observation.images.{cam}": images[cam] for cam in self.cameras
        }
        if state is not None:
            observation["observation.state"] = torch.from_numpy(state)
        
        # 如果提供了归一化统计，进行归一化
        if self.normalize_stats is not None:
            action_chunk = self._normalize_actions(action_chunk)
        
        return observation, torch.from_numpy(action_chunk)
    
    def _get_video_path(self, ep_idx: int, camera: str) -> Path:
        """获取视频文件路径"""
        chunk = ep_idx // 1000
        video_dir = self.video_base / f"chunk-{chunk:03d}" / f"observation.images.{camera}"
        video_file = video_dir / f"episode_{ep_idx:06d}.mp4"
        return video_file
    
    def _read_video_frame(self, video_path: Path, frame_idx: int) -> np.ndarray:
        """优化的视频帧读取：使用帧缓存 + 高效PyAV解码"""
        video_str = str(video_path)
        cache_key = f"{video_str}_{frame_idx}"
        
        # 优先检查帧缓存
        if cache_key in self.frame_cache:
            return self.frame_cache[cache_key]
        
        is_av1 = self.video_codec and "av1" in str(self.video_codec).lower()
        h, w = self.image_size
        
        if AV_AVAILABLE and is_av1:
            try:
                # 使用PyAV快速定位帧（关键帧加速）
                with av.open(video_str, options={'threads': '1'}) as container:
                    stream = container.streams.video[0]
                    # 启用快速解码
                    stream.thread_type = "frame"
                    
                    # 计算时间戳并seek到最近关键帧
                    avg_fps = stream.average_rate
                    if avg_fps is not None:
                        target_pts = int(frame_idx * stream.time_base * avg_fps)
                        container.seek(target_pts, stream=stream, backward=True)
                    
                    # 解码直到目标帧
                    for packet in container.demux(stream):
                        for frame in packet.decode():
                            if frame.index == frame_idx:
                                img = frame.to_ndarray(format='rgb24')
                                # 添加到帧缓存
                                self._add_to_cache(cache_key, img)
                                return img
                            if frame.index > frame_idx:
                                break
                    # fallback: 从头开始找
                    container.seek(0)
                    for i, frame in enumerate(container.decode(stream)):
                        if i == frame_idx:
                            img = frame.to_ndarray(format='rgb24')
                            self._add_to_cache(cache_key, img)
                            return img
                        if i > frame_idx:
                            break
            except Exception:
                return np.zeros((h, w, 3), dtype=np.uint8)
        
        try:
            cap = self.video_cache.get(video_str)
            if cap is None or not hasattr(cap, 'set'):
                cap = cv2.VideoCapture(video_str)
                if not cap.isOpened():
                    if is_av1:
                        return np.zeros((h, w, 3), dtype=np.uint8)
                    raise RuntimeError(f"无法打开视频文件: {video_path}")
                self.video_cache[video_str] = cap
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                if is_av1:
                    return np.zeros((h, w, 3), dtype=np.uint8)
                raise RuntimeError(f"读取帧 {frame_idx} 失败: {video_path}")
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._add_to_cache(cache_key, frame_rgb)
            return frame_rgb
        except Exception:
            if is_av1:
                return np.zeros((h, w, 3), dtype=np.uint8)
            raise
    
    def _add_to_cache(self, key: str, frame: np.ndarray):
        """添加帧到缓存，LRU策略"""
        if len(self.frame_cache) >= self.max_cache_size:
            # 移除最早的条目
            oldest_key = next(iter(self.frame_cache))
            del self.frame_cache[oldest_key]
        self.frame_cache[key] = frame
    
    def _normalize_actions(self, action: np.ndarray) -> np.ndarray:
        """归一化动作"""
        if "action_mean" in self.normalize_stats and "action_std" in self.normalize_stats:
            mean = self.normalize_stats["action_mean"]
            std = self.normalize_stats["action_std"]
            return (action - mean) / (std + 1e-7)
        return action
    
    def close(self):
        """关闭所有打开的视频文件"""
        for obj in self.video_cache.values():
            try:
                if hasattr(obj, 'release'):
                    obj.release()
                elif hasattr(obj, 'close'):
                    obj.close()
            except Exception:
                pass
        self.video_cache.clear()
    
    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def compute_dataset_statistics(dataset: Dataset) -> Dict:
    """计算数据集的统计信息（用于归一化）"""
    print("正在计算数据集统计信息...")
    all_actions = []
    
    for i in range(min(len(dataset), 1000)):  # 采样1000个样本以加快速度
        _, actions = dataset[i]
        if isinstance(actions, torch.Tensor):
            all_actions.append(actions.numpy())
        else:
            all_actions.append(actions)
    
    all_actions = np.concatenate(all_actions, axis=0)
    
    stats = {
        "action_mean": np.mean(all_actions, axis=0),
        "action_std": np.std(all_actions, axis=0),
        "action_min": np.min(all_actions, axis=0),
        "action_max": np.max(all_actions, axis=0),
    }
    
    return stats


def create_environment_dataset(
    env_dir: str,
    cameras: List[str] = None,
    image_size: Tuple[int, int] = (224, 224),
    action_chunk_size: int = 10,
) -> CalvinV21Dataset:
    """创建单个环境的数据集"""
    return CalvinV21Dataset(
        root_dir=env_dir,
        cameras=cameras,
        image_size=image_size,
        action_chunk_size=action_chunk_size,
    )


def create_multi_environment_dataset(
    env_dirs: List[str],
    cameras: List[str] = None,
    image_size: Tuple[int, int] = (224, 224),
    action_chunk_size: int = 10,
) -> ConcatDataset:
    """创建多个环境的混合数据集"""
    datasets = []
    for env_dir in env_dirs:
        ds = create_environment_dataset(
            env_dir=env_dir,
            cameras=cameras,
            image_size=image_size,
            action_chunk_size=action_chunk_size,
        )
        datasets.append(ds)
        print(f"加载环境数据集: {env_dir}, 总帧数: {len(ds)}")
    
    return ConcatDataset(datasets)
