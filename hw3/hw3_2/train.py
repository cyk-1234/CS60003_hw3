#!/usr/bin/env python3
"""
统一的 ACT 训练脚本 - 支持单一和多环境训练
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
from datetime import datetime
import logging

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.configs.types import FeatureType, PolicyFeature

from dataset import create_environment_dataset, create_multi_environment_dataset, compute_dataset_statistics
from experiment_config import ExperimentConfig

# 尝试导入 SwanLab
try:
    import swanlab
    SWANLAB_AVAILABLE = True
except ImportError:
    SWANLAB_AVAILABLE = False
    print("警告: SwanLab 未安装，将不使用实验追踪功能")


def recommend_batch_size(device: torch.device, default: int = 32) -> int:
    """根据当前设备显存推荐 batch_size。"""
    if device.type != "cuda":
        return min(default, 16)
    props = torch.cuda.get_device_properties(device)
    total_gb = props.total_memory / 1024**3
    # 考虑混合精度训练，batch_size可以更大
    if total_gb >= 24:
        return 64
    if total_gb >= 16:
        return 32
    if total_gb >= 12:
        return 24
    if total_gb >= 8:
        return 16
    return 8


class ACTTrainer:
    """ACT 模型训练器"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = self._resolve_device(config.device)
        self._setup_logging()
        self._log_device_info()
        self._setup_seed()
        self._init_swanlab()

    def _resolve_device(self, device_str: str) -> torch.device:
        """解析并验证运行设备。"""
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")

        if device_str.startswith("cuda") and not torch.cuda.is_available():
            print("警告: 未检测到可用 CUDA 设备，已退回到 CPU 模式。")
            return torch.device("cpu")

        return torch.device(device_str)

    def _log_device_info(self):
        """记录所选设备信息。"""
        self.logger.info(f"使用设备: {self.device}")
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            self.logger.info(f"GPU: {props.name}, 显存: {props.total_memory // 1024**2} MB")
            if props.total_memory < 12 * 1024**3:
                self.logger.warning("检测到显存较小，建议减小 batch_size 以避免 CUDA OOM。")
        
    def _setup_logging(self):
        """设置日志"""
        log_file = Path(self.config.logs_dir) / "train.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def _setup_seed(self):
        """设置随机种子"""
        if self.config.deterministic:
            torch.manual_seed(self.config.seed)
            np.random.seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)
            torch.backends.cudnn.deterministic = True
    
    def _init_swanlab(self):
        """初始化 SwanLab"""
        self.swanlab_run = None
        if self.config.use_swanlab and SWANLAB_AVAILABLE:
            try:
                self.swanlab_run = swanlab.init(
                    project=self.config.swanlab_project,
                    experiment_name=self.config.experiment_id,
                    description=self.config.description,
                    config=self.config.to_dict()
                )
                self.logger.info("SwanLab 初始化成功")
            except Exception as e:
                self.logger.warning(f"SwanLab 初始化失败: {e}")
    
    def log_metrics(self, metrics: dict, step: int):
        """记录训练指标"""
        if self.swanlab_run:
            try:
                self.swanlab_run.log(metrics, step=step)
            except Exception as e:
                self.logger.warning(f"SwanLab 记录失败: {e}")
    
    def _create_dataset(self):
        """创建数据集"""
        self.logger.info(f"创建数据集，训练环境: {self.config.environments}")
        
        # 构建环境目录列表
        env_dirs = []
        for env in self.config.environments:
            env_dir = f"{self.config.data_base_dir}/calvin_task_ABC_D_lerobot_{'ABCD'.index(env)}_4"
            env_dirs.append(env_dir)
            self.logger.info(f"  环境 {env}: {env_dir}")
        
        # 创建数据集
        if len(env_dirs) == 1:
            self.dataset = create_environment_dataset(
                env_dirs[0],
                cameras=["image", "wrist_image"],
                image_size=(
                    self.config.network_config.image_size,
                    self.config.network_config.image_size
                ),
                action_chunk_size=self.config.training_config.action_chunk_size
            )
        else:
            self.dataset = create_multi_environment_dataset(
                env_dirs,
                cameras=["image", "wrist_image"],
                image_size=(
                    self.config.network_config.image_size,
                    self.config.network_config.image_size
                ),
                action_chunk_size=self.config.training_config.action_chunk_size
            )
        
        self.logger.info(f"数据集总样本数: {len(self.dataset)}")
        
        # 计算统计信息（可通过环境变量跳过以便快速验证）
        if os.environ.get("SKIP_DATASET_STATS", "0") == "1":
            self.logger.info("已设置 SKIP_DATASET_STATS=1，跳过数据统计计算以加快验证")
            # 返回占位统计
            stats = {
                "action_mean": 0.0,
                "action_std": 1.0,
                "action_min": 0.0,
                "action_max": 0.0,
            }
        else:
            stats = compute_dataset_statistics(self.dataset)
            self.logger.info(f"动作统计: mean={stats['action_mean']}, std={stats['action_std']}")

        return stats
    
    def _create_dataloader(self):
        """创建数据加载器 - 优化版本"""
        # 自动推荐最优num_workers (CPU核数的一半)
        if self.config.training_config.num_workers == 0:
            import multiprocessing
            num_workers = min(8, max(2, multiprocessing.cpu_count() // 2))
            self.config.training_config.num_workers = num_workers
            self.logger.info(f"自动设置 num_workers = {num_workers}")
        
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.config.training_config.batch_size,
            shuffle=True,
            num_workers=self.config.training_config.num_workers,
            pin_memory=self.config.training_config.pin_memory,
            prefetch_factor=(4 if self.config.training_config.num_workers > 0 else None),
            persistent_workers=(True if self.config.training_config.num_workers > 0 else False),
            drop_last=True
        )
        self.logger.info(f"DataLoader 创建完成，每个epoch {len(self.dataloader)} 个batch")
        self.logger.info(f"  batch_size = {self.config.training_config.batch_size}")
        self.logger.info(f"  num_workers = {self.config.training_config.num_workers}")
        self.logger.info(f"  pin_memory = {self.config.training_config.pin_memory}")
        self.logger.info(f"  persistent_workers = {self.config.training_config.num_workers > 0}")
    
    def _create_model(self):
        """创建 ACT 模型"""
        self.logger.info("创建 ACT 模型...")
        
        # 配置 ACT
        cfg = ACTConfig()
        cfg.optimizer_lr = self.config.training_config.learning_rate
        cfg.kl_weight = self.config.training_config.kl_loss_weight
        cfg.chunk_size = self.config.training_config.action_chunk_size
        cfg.n_action_steps = self.config.training_config.action_chunk_size
        cfg.use_vae = self.config.network_config.use_vae
        cfg.vision_backbone = self.config.network_config.vision_backbone
        cfg.pretrained_backbone_weights = self.config.network_config.pretrained_backbone_weights
        cfg.device = str(self.device)
        cfg.optimizer_weight_decay = self.config.training_config.weight_decay

        # ACT expects input_features and output_features to describe tensors.
        image_size = self.config.network_config.image_size
        action_dim = self.config.network_config.action_dim
        cfg.input_features = {
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)),
            "observation.images.wrist_image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(self.config.network_config.state_dim,)),
        }
        cfg.output_features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        }
        
        # 禁用自动推送到 Hub
        cfg.push_to_hub = False
        if hasattr(cfg, "wandb"):
            try:
                cfg.wandb.enable = False
            except Exception:
                pass

        if hasattr(cfg, "use_wandb"):
            cfg.use_wandb = False
        
        # 创建策略
        self.policy = ACTPolicy(cfg)
        self.policy = self.policy.to(self.device)
        self.policy.train()
        
        self.logger.info(f"模型参数数量: {sum(p.numel() for p in self.policy.parameters()):,}")
    
    def _create_optimizer(self):
        """创建优化器"""
        if self.config.training_config.optimizer.lower() == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.policy.parameters(),
                lr=self.config.training_config.learning_rate,
                weight_decay=self.config.training_config.weight_decay
            )
        elif self.config.training_config.optimizer.lower() == "adam":
            self.optimizer = torch.optim.Adam(
                self.policy.parameters(),
                lr=self.config.training_config.learning_rate,
                weight_decay=self.config.training_config.weight_decay
            )
        else:
            self.optimizer = torch.optim.SGD(
                self.policy.parameters(),
                lr=self.config.training_config.learning_rate,
                weight_decay=self.config.training_config.weight_decay,
                momentum=0.9
            )
        
        self.logger.info(f"优化器: {self.config.training_config.optimizer}")
    
    def _create_scheduler(self):
        """创建学习率调度器"""
        def warmup_scheduler(step):
            if step < self.config.training_config.warmup_steps:
                return float(step) / float(max(1, self.config.training_config.warmup_steps))
            return 1.0
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            warmup_scheduler
        )
    
    def train(self):
        """训练循环 - 优化版本（混合精度 + CUDA流）"""
        self.logger.info("=" * 80)
        self.logger.info(f"开始训练: {self.config.experiment_name}")
        self.logger.info("=" * 80)
        
        # 记录实验配置
        config_path = Path(self.config.logs_dir) / "config.json"
        self.config.save(str(config_path))
        
        # 创建数据集和模型
        self._create_dataset()
        self._create_dataloader()
        self._create_model()
        self._create_optimizer()
        self._create_scheduler()
        
        # 启用混合精度训练
        use_amp = self.config.training_config.mixed_precision and self.device.type == "cuda"
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        if use_amp:
            self.logger.info("✅ 已启用自动混合精度 (AMP) 训练")
        
        # 创建CUDA流用于数据传输重叠
        if self.device.type == "cuda":
            data_stream = torch.cuda.Stream()
            self.logger.info("✅ 已启用CUDA流进行数据传输重叠")
        else:
            data_stream = None
        
        num_epochs = self.config.training_config.num_epochs
        total_steps = len(self.dataloader) * num_epochs
        
        self.logger.info(f"总训练步数: {total_steps}")
        self.logger.info(f"每个epoch步数: {len(self.dataloader)}")
        
        # 训练循环
        global_step = 0
        start_epoch = 0
        best_loss = float('inf')
        metrics_history = {
            'loss': [],
            'l1_loss': [],
            'kl_loss': [],
            'learning_rate': []
        }
        
        # 检查是否存在best_model，如果有则恢复训练
        best_model_path = Path(self.config.checkpoint_dir) / "best_model.pth"
        if best_model_path.exists():
            self.logger.info(f"发现已存在的最佳模型: {best_model_path}")
            self.logger.info("正在恢复训练状态...")
            
            checkpoint = torch.load(best_model_path, map_location=self.device)
            
            # 恢复模型权重
            self.policy.load_state_dict(checkpoint['model_state_dict'], strict=False)
            
            # 恢复优化器状态
            if 'optimizer_state_dict' in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    self.logger.info("✅ 优化器状态已恢复")
                except Exception as e:
                    self.logger.warning(f"⚠️  无法恢复优化器状态: {e}，将使用新的优化器")
            
            # 恢复训练进度
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                self.logger.info(f"✅ 从 epoch {start_epoch} 继续训练")
            
            if 'loss' in checkpoint:
                best_loss = checkpoint['loss']
                self.logger.info(f"✅ 最佳损失已恢复: {best_loss:.6f}")
            
            if 'step' in checkpoint:
                global_step = checkpoint['step']
                self.logger.info(f"✅ 全局步数已恢复: {global_step}")
            
            # 恢复训练历史
            history_path = Path(self.config.logs_dir) / "training_history.json"
            if history_path.exists():
                with open(history_path, 'r') as f:
                    metrics_history = json.load(f)
                self.logger.info(f"✅ 训练历史已恢复，已有 {len(metrics_history['loss'])} 个epoch记录")
            
            self.logger.info("=" * 80)
            self.logger.info(f"训练恢复成功！将从 epoch {start_epoch}/{num_epochs} 继续")
            self.logger.info("=" * 80)
        
        for epoch in range(start_epoch, num_epochs):
            epoch_loss = 0.0
            epoch_l1_loss = 0.0
            epoch_kl_loss = 0.0
            num_batches = 0
            
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch_idx, (batch_obs, batch_act) in enumerate(pbar):
                # 使用CUDA流重叠数据传输
                if data_stream is not None:
                    with torch.cuda.stream(data_stream):
                        batch_obs = {k: v.to(self.device, non_blocking=True) for k, v in batch_obs.items()}
                        batch_act = batch_act.to(self.device, non_blocking=True)
                    torch.cuda.current_stream().wait_stream(data_stream)
                else:
                    batch_obs = {k: v.to(self.device) for k, v in batch_obs.items()}
                    batch_act = batch_act.to(self.device)
                
                # 前向传播和损失计算（混合精度）
                try:
                    batch_obs["action"] = batch_act
                    batch_obs["action_is_pad"] = torch.zeros(
                        batch_act.shape[:2], dtype=torch.bool, device=self.device
                    )
                    
                    # 使用自动混合精度
                    with torch.amp.autocast('cuda', enabled=use_amp, dtype=torch.float16):
                        loss, loss_dict = self.policy(batch_obs)
                    
                    # 确保从 loss_dict 中取到的值为 tensor，以安全调用 .item()
                    l1_loss_val = loss_dict.get("l1_loss", 0.0)
                    kl_loss_val = loss_dict.get("kld_loss", 0.0)
                    if not isinstance(l1_loss_val, torch.Tensor):
                        l1_loss = torch.tensor(l1_loss_val, device=self.device)
                    else:
                        l1_loss = l1_loss_val
                    if not isinstance(kl_loss_val, torch.Tensor):
                        kl_loss = torch.tensor(kl_loss_val, device=self.device)
                    else:
                        kl_loss = kl_loss_val
                except Exception as e:
                    self.logger.error(f"计算损失失败: {e}")
                    continue
                
                # 反向传播（使用GradScaler进行混合精度）
                self.optimizer.zero_grad(set_to_none=True)  # set_to_none=True 更高效
                if use_amp:
                    scaler.scale(loss).backward()
                    # 梯度裁剪需要在unscale之后
                    scaler.unscale_(self.optimizer)
                    if self.config.training_config.gradient_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.policy.parameters(),
                            self.config.training_config.gradient_clip_norm
                        )
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if self.config.training_config.gradient_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.policy.parameters(),
                            self.config.training_config.gradient_clip_norm
                        )
                    self.optimizer.step()
                
                self.scheduler.step()  # 正确顺序：在 optimizer.step() 和 scaler.update() 之后
                
                # 统计
                epoch_loss += loss.item()
                epoch_l1_loss += l1_loss.item()
                epoch_kl_loss += kl_loss.item()
                num_batches += 1
                global_step += 1
                
                # 日志记录
                if global_step % self.config.log_frequency == 0:
                    avg_loss = epoch_loss / num_batches
                    avg_l1 = epoch_l1_loss / num_batches
                    avg_kl = epoch_kl_loss / num_batches
                    current_lr = self.optimizer.param_groups[0]['lr']
                    
                    log_msg = f"Step {global_step}: Loss={avg_loss:.4f}, L1={avg_l1:.4f}, KL={avg_kl:.4f}, LR={current_lr:.2e}"
                    self.logger.info(log_msg)
                    pbar.set_postfix({
                        'loss': f'{avg_loss:.4f}',
                        'l1': f'{avg_l1:.4f}',
                        'kl': f'{avg_kl:.4f}'
                    })
                    
                    # SwanLab 记录
                    self.log_metrics({
                        'train/loss': avg_loss,
                        'train/l1_loss': avg_l1,
                        'train/kl_loss': avg_kl,
                        'train/learning_rate': current_lr,
                        'train/epoch': epoch + batch_idx / len(self.dataloader)
                    }, step=global_step)
                
                # 保存检查点 - 已禁用，只保留最佳模型以节省存储空间
                # if global_step % self.config.save_checkpoint_frequency == 0:
                #     checkpoint_path = Path(self.config.checkpoint_dir) / f"checkpoint_step_{global_step}.pth"
                #     torch.save({
                #         'step': global_step,
                #         'epoch': epoch,
                #         'model_state_dict': self.policy.state_dict(),
                #         'optimizer_state_dict': self.optimizer.state_dict(),
                #         'loss': epoch_loss / num_batches,
                #     }, checkpoint_path)
                #     self.logger.info(f"检查点已保存: {checkpoint_path}")
                
                # 快速退出条件（用于快速本地验证）
                if getattr(self.config, "max_batches", 0) > 0 and global_step >= self.config.max_batches:
                    self.logger.info(f"达到 max_batches={self.config.max_batches}，提前终止训练以加快验证")
                    break
            
            # Epoch 统计
            avg_epoch_loss = epoch_loss / num_batches
            avg_epoch_l1 = epoch_l1_loss / num_batches
            avg_epoch_kl = epoch_kl_loss / num_batches
            
            metrics_history['loss'].append(avg_epoch_loss)
            metrics_history['l1_loss'].append(avg_epoch_l1)
            metrics_history['kl_loss'].append(avg_epoch_kl)
            metrics_history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            self.logger.info(f"Epoch {epoch+1} 完成 - Loss: {avg_epoch_loss:.4f}, L1: {avg_epoch_l1:.4f}, KL: {avg_epoch_kl:.4f}")
            
            # 保存最佳模型
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                best_model_path = Path(self.config.checkpoint_dir) / "best_model.pth"
                torch.save({
                    'epoch': epoch,
                    'step': global_step,
                    'model_state_dict': self.policy.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'loss': avg_epoch_loss,
                }, best_model_path)
                self.logger.info(f"最佳模型已保存: {best_model_path}")
        
        # 保存训练历史
        history_path = Path(self.config.logs_dir) / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(metrics_history, f, indent=2)
        self.logger.info(f"训练历史已保存: {history_path}")
        
        self.logger.info("=" * 80)
        self.logger.info("训练完成！")
        self.logger.info("=" * 80)
        
        return metrics_history


def main():
    """主程序"""
    import argparse
    
    parser = argparse.ArgumentParser(description="ACT 训练脚本")
    parser.add_argument(
        "--mode",
        choices=["single", "multi"],
        default="single",
        help="训练模式: 单一环境或多环境"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="A",
        help="环境名称或逗号分隔的环境列表 (用于多环境模式)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="训练轮数"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="批量大小"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="学习率"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "cuda:0"],
        help="运行设备：auto / cpu / cuda / cuda:0"
    )
    parser.add_argument(
        "--auto-batch-size",
        action="store_true",
        help="根据 GPU 显存自动调整 batch_size"
    )
    parser.add_argument(
        "--use-swanlab",
        action="store_true",
        default=True,
        help="是否使用 SwanLab (默认启用，使用 --no-use-swanlab 禁用)"
    )
    parser.add_argument(
        "--no-use-swanlab",
        action="store_true",
        default=False,
        help="禁用 SwanLab"
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="快速验证时最多处理的 batch 数（0 表示不限制）"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="数据集根目录 (默认: ./data)"
    )
    
    args = parser.parse_args()
    
    # 创建配置
    from experiment_config import get_config_single_env, get_config_multi_env
    
    if args.mode == "single":
        config = get_config_single_env(args.env)
    else:
        envs = [e.strip() for e in args.env.split(",")]
        config = get_config_multi_env(envs)
    
    config.training_config.num_epochs = args.epochs
    config.training_config.batch_size = args.batch_size
    config.training_config.learning_rate = args.lr
    config.device = args.device
    config.use_swanlab = args.use_swanlab and not args.no_use_swanlab
    config.data_base_dir = args.data_dir
    # 将快速验证的 max_batches 传入 config
    config.max_batches = args.max_batches

    # 当在 CPU 上运行时，降低 DataLoader 并行度以便快速验证
    if not torch.cuda.is_available() or config.device == "cpu":
        config.training_config.num_workers = 0
        config.training_config.pin_memory = False

    if args.auto_batch_size:
        actual_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        config.training_config.batch_size = recommend_batch_size(actual_device)
        print(f"自动 batch_size 已设置为: {config.training_config.batch_size}")
    
    # 训练
    trainer = ACTTrainer(config)
    metrics = trainer.train()


if __name__ == "__main__":
    main()
