#!/usr/bin/env python3
"""
零样本评估脚本 - 在未见环境上评估训练好的 ACT 模型
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
import json
import logging
from tqdm import tqdm
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.configs.types import FeatureType, PolicyFeature
from dataset import create_environment_dataset, compute_dataset_statistics
from experiment_config import ExperimentConfig

# 尝试导入 SwanLab
try:
    import swanlab
    SWANLAB_AVAILABLE = True
except ImportError:
    SWANLAB_AVAILABLE = False
    print("警告: SwanLab 未安装，将不使用实验追踪功能")


class ACTEvaluator:
    """ACT 模型评估器"""
    
    def __init__(self, model_path: str, config: ExperimentConfig, use_swanlab: bool = True):
        """
        初始化评估器
        
        Args:
            model_path: 训练好的模型权重路径
            config: 实验配置
            use_swanlab: 是否使用 SwanLab
        """
        self.model_path = model_path
        self.config = config
        self.use_swanlab = use_swanlab
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.swanlab_run = None
        
        self._setup_logging()
        self._init_swanlab()
        self._load_model()
    
    def _init_swanlab(self):
        """初始化 SwanLab"""
        if self.use_swanlab and SWANLAB_AVAILABLE:
            try:
                self.swanlab_run = swanlab.init(
                    project=self.config.swanlab_project if hasattr(self.config, 'swanlab_project') else "act_calvin_evaluation",
                    experiment_name=f"eval_{self.config.experiment_name}" if hasattr(self.config, 'experiment_name') else "act_evaluation",
                    config={
                        "model_path": self.model_path,
                        "experiment_name": self.config.experiment_name if hasattr(self.config, 'experiment_name') else "unknown",
                    }
                )
                self.logger.info("SwanLab 初始化成功")
            except Exception as e:
                self.logger.warning(f"SwanLab 初始化失败: {e}")
    
    def log_metrics(self, metrics: Dict, step: int = None):
        """记录评估指标到 SwanLab"""
        if self.swanlab_run:
            try:
                if step is not None:
                    self.swanlab_run.log(metrics, step=step)
                else:
                    self.swanlab_run.log(metrics)
            except Exception as e:
                self.logger.warning(f"SwanLab 记录失败: {e}")
    
    def log_image(self, image_path: str, caption: str = None):
        """上传图片到 SwanLab"""
        if self.swanlab_run:
            try:
                self.swanlab_run.log({"evaluation_plot": swanlab.Image(str(image_path), caption=caption)})
            except Exception as e:
                self.logger.warning(f"SwanLab 图片上传失败: {e}")
    
    def _setup_logging(self):
        """设置日志"""
        log_file = Path(self.config.results_dir) / "evaluation.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def _load_model(self):
        """加载模型"""
        self.logger.info(f"加载模型: {self.model_path}")
        
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # 使用与训练时相同的配置
        cfg = ACTConfig()
        cfg.use_vae = self.config.network_config.use_vae
        cfg.vision_backbone = self.config.network_config.vision_backbone
        cfg.pretrained_backbone_weights = self.config.network_config.pretrained_backbone_weights
        cfg.chunk_size = self.config.evaluation_config.eval_action_chunk_size
        cfg.n_action_steps = self.config.evaluation_config.eval_action_chunk_size
        cfg.device = str(self.device)
        cfg.push_to_hub = False
        
        # 配置输入输出特征 - 必须与训练时一致
        image_size = self.config.network_config.image_size
        action_dim = self.config.network_config.action_dim
        state_dim = self.config.network_config.state_dim
        
        cfg.input_features = {
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)),
            "observation.images.wrist_image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        }
        cfg.output_features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        }
        
        self.policy = ACTPolicy(cfg)
        self.policy.load_state_dict(state_dict, strict=False)
        self.policy = self.policy.to(self.device)
        self.policy.eval()
        
        self.logger.info("模型加载成功")
    
    def evaluate_single_episode(
        self,
        observation_sequence: Dict,
        action_sequence: np.ndarray,
    ) -> Dict:
        """
        评估单个episode的动作预测
        
        Args:
            observation_sequence: 观测序列
            action_sequence: 真实动作序列
        
        Returns:
            评估指标字典
        """
        metrics = {
            'action_l1_loss': 0.0,
            'action_l2_loss': 0.0,
            'action_pred': [],
            'action_true': [],
        }
        
        with torch.no_grad():
            # 仅使用第一帧观测进行预测
            first_obs = {}
            for key in observation_sequence:
                first_obs[key] = observation_sequence[key][0:1].to(self.device)
            
            # 预测动作
            try:
                predicted_action = self.policy.select_action(first_obs)
                predicted_action = predicted_action.detach().cpu().numpy()
            except Exception as e:
                self.logger.error(f"动作预测失败: {e}")
                return metrics
            
            # 获取真实动作
            true_action = action_sequence[0]
            
            # 计算误差
            l1_loss = np.mean(np.abs(predicted_action - true_action))
            l2_loss = np.mean(np.square(predicted_action - true_action))
            
            metrics['action_l1_loss'] = l1_loss
            metrics['action_l2_loss'] = l2_loss
            # 确保预测形状: (chunk_size, action_dim) -> 取第一个动作进行分析
            if predicted_action.ndim == 2:
                metrics['action_pred'] = predicted_action[0]
            else:
                metrics['action_pred'] = predicted_action
            if true_action.ndim == 2:
                metrics['action_true'] = true_action[0]
            else:
                metrics['action_true'] = true_action
        
        return metrics
    
    def _collate_fn(self, batch):
        """自定义批处理函数"""
        obs_batch = {}
        actions_batch = []
        
        for obs, actions in batch:
            # 收集观测
            for key, val in obs.items():
                if key not in obs_batch:
                    obs_batch[key] = []
                if isinstance(val, torch.Tensor):
                    obs_batch[key].append(val)
                else:
                    obs_batch[key].append(torch.from_numpy(val))
            
            actions_batch.append(actions)
        
        # 堆叠观测
        for key in obs_batch:
            obs_batch[key] = torch.stack(obs_batch[key], dim=0)
        
        # 堆叠动作
        if isinstance(actions_batch[0], torch.Tensor):
            actions_batch = torch.stack(actions_batch, dim=0)
        else:
            actions_batch = np.stack(actions_batch, axis=0)
        
        return obs_batch, actions_batch
    
    def _evaluate_batch(self, obs_batch: Dict[str, torch.Tensor], actions_batch: np.ndarray) -> Dict:
        """
        批量评估模型性能
        
        Args:
            obs_batch: 观测数据批次
            actions_batch: 真实动作序列批次
        
        Returns:
            评估指标字典
        """
        metrics = {}
        
        try:
            with torch.no_grad(), torch.amp.autocast('cuda', enabled=self.device.type == "cuda"):
                outputs = self.policy.select_action(obs_batch)
            
            # 获取预测动作 - outputs可能是字典或直接的tensor
            if isinstance(outputs, dict):
                predicted_actions = outputs['action'].cpu().numpy()
            else:
                predicted_actions = outputs.cpu().numpy()
            
            # 获取真实动作的第一个时间步
            true_actions = actions_batch[:, 0, :]  # (batch_size, action_dim)
            
            # 确保预测形状正确
            if predicted_actions.ndim == 3:
                # (batch_size, chunk_size, action_dim) -> 取第一个时间步
                pred_actions = predicted_actions[:, 0, :]
            elif predicted_actions.ndim == 2:
                # (batch_size, action_dim)
                pred_actions = predicted_actions
            else:
                raise ValueError(f"Unexpected prediction shape: {predicted_actions.shape}")
            
            # 对齐 batch 维度（处理最后一个不完整 batch 的情况）
            batch_size = min(pred_actions.shape[0], true_actions.shape[0])
            pred_actions = pred_actions[:batch_size]
            true_actions = true_actions[:batch_size]
            
            # 计算每个样本的误差
            batch_l1_loss = np.mean(np.abs(pred_actions - true_actions), axis=1)
            batch_l2_loss = np.mean(np.square(pred_actions - true_actions), axis=1)
            
            metrics['action_l1_loss'] = batch_l1_loss.tolist()
            metrics['action_l2_loss'] = batch_l2_loss.tolist()
            metrics['action_pred'] = pred_actions.tolist()
            metrics['action_true'] = true_actions.tolist()
            
        except Exception as e:
            self.logger.error(f"批量动作预测失败: {e}")
            import traceback
            traceback.print_exc()
            # 返回空结果
            metrics['action_l1_loss'] = []
            metrics['action_l2_loss'] = []
            metrics['action_pred'] = []
            metrics['action_true'] = []
        
        return metrics
    
    def evaluate_on_dataset(self, test_env: str, num_samples: int = 100, batch_size: int = 32) -> Dict:
        """
        在测试环境上评估模型
        
        Args:
            test_env: 测试环境名称
            num_samples: 评估样本数，-1表示评估所有样本
            batch_size: 批量评估的批次大小
        
        Returns:
            聚合的评估指标
        """
        self.logger.info(f"在环境 {test_env} 上进行零样本评估...")
        
        # 创建测试数据集
        test_env_idx = 'ABCD'.index(test_env)
        test_env_dir = f"{self.config.data_base_dir}/calvin_task_ABC_D_lerobot_{test_env_idx}_4"
        
        self.logger.info(f"测试数据集路径: {test_env_dir}")
        
        dataset = create_environment_dataset(
            test_env_dir,
            cameras=["image", "wrist_image"],
            image_size=(self.config.network_config.image_size, self.config.network_config.image_size),
            action_chunk_size=self.config.evaluation_config.eval_action_chunk_size
        )
        
        # 聚合指标
        all_l1_losses = []
        all_l2_losses = []
        all_predictions = []
        all_targets = []
        
        # 确定评估样本数
        if num_samples == -1:
            num_samples = len(dataset)
            self.logger.info(f"评估所有 {num_samples} 个样本...")
        else:
            num_samples = min(num_samples, len(dataset))
            self.logger.info(f"评估 {num_samples} 个样本...")
        
        indices = np.random.choice(len(dataset), num_samples, replace=False) if num_samples < len(dataset) else np.arange(len(dataset))
        
        # 创建DataLoader用于批量评估
        from torch.utils.data import DataLoader, Subset
        
        subset = Subset(dataset, indices)
        dataloader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
        
        total_batches = len(dataloader)
        pbar = tqdm(dataloader, desc="正在评估")
        
        for batch_idx, (obs_batch, actions_batch) in enumerate(pbar):
            try:
                # 将观测移动到GPU
                for key in obs_batch:
                    obs_batch[key] = obs_batch[key].to(self.device, non_blocking=True)
                
                # 获取真实动作
                if isinstance(actions_batch, torch.Tensor):
                    actions_batch = actions_batch.numpy()
                
                # 批量评估
                batch_metrics = self._evaluate_batch(obs_batch, actions_batch)
                
                batch_l1 = batch_metrics['action_l1_loss']
                batch_l2 = batch_metrics['action_l2_loss']
                batch_pred = batch_metrics['action_pred']
                batch_true = batch_metrics['action_true']
                
                all_l1_losses.extend(batch_l1)
                all_l2_losses.extend(batch_l2)
                all_predictions.extend(batch_pred)
                all_targets.extend(batch_true)
                
                current_mean_l1 = np.mean(all_l1_losses)
                pbar.set_postfix({'l1_loss': f"{current_mean_l1:.4f}"})
                
                # 记录到SwanLab
                global_step = (batch_idx + 1) * batch_size
                self.log_metrics({
                    'eval/step_l1_loss': current_mean_l1,
                    'eval/step_l2_loss': np.mean(all_l2_losses),
                }, step=global_step)
                
            except Exception as e:
                self.logger.warning(f"评估批次 {batch_idx} 失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # 汇总结果
        results = {
            'num_samples': len(all_l1_losses),
            'action_l1_loss_mean': np.mean(all_l1_losses),
            'action_l1_loss_std': np.std(all_l1_losses),
            'action_l2_loss_mean': np.mean(all_l2_losses),
            'action_l2_loss_std': np.std(all_l2_losses),
            'action_l1_losses': all_l1_losses,
            'action_l2_losses': all_l2_losses,
            'predictions': np.array(all_predictions),
            'targets': np.array(all_targets),
        }
        
        # 上传最终汇总指标到SwanLab
        self.log_metrics({
            'eval/action_l1_loss_mean': float(results['action_l1_loss_mean']),
            'eval/action_l1_loss_std': float(results['action_l1_loss_std']),
            'eval/action_l2_loss_mean': float(results['action_l2_loss_mean']),
            'eval/action_l2_loss_std': float(results['action_l2_loss_std']),
            'eval/num_samples': int(results['num_samples']),
        })
        
        return results
    
    def visualize_results(self, results: Dict, test_env: str):
        """
        可视化评估结果
        
        Args:
            results: 评估结果
            test_env: 测试环境名称
        """
        self.logger.info("正在生成可视化图表...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f"ACT 模型在环境 {test_env} 上的零样本评估结果", fontsize=16)
        
        # L1 损失分布
        axes[0, 0].hist(results['action_l1_losses'], bins=30, edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(results['action_l1_loss_mean'], color='red', linestyle='--', label=f"均值: {results['action_l1_loss_mean']:.4f}")
        axes[0, 0].set_xlabel('Action L1 Loss')
        axes[0, 0].set_ylabel('频率')
        axes[0, 0].set_title('L1 损失分布')
        axes[0, 0].legend()
        
        # L2 损失分布
        axes[0, 1].hist(results['action_l2_losses'], bins=30, edgecolor='black', alpha=0.7, color='orange')
        axes[0, 1].axvline(results['action_l2_loss_mean'], color='red', linestyle='--', label=f"均值: {results['action_l2_loss_mean']:.4f}")
        axes[0, 1].set_xlabel('Action L2 Loss')
        axes[0, 1].set_ylabel('频率')
        axes[0, 1].set_title('L2 损失分布')
        axes[0, 1].legend()
        
        # 预测 vs 真实动作维度 0
        samples_to_plot = min(100, len(results['predictions']))
        axes[1, 0].plot(results['predictions'][:samples_to_plot, 0], 'b-', label='预测', alpha=0.7)
        axes[1, 0].plot(results['targets'][:samples_to_plot, 0], 'r--', label='真实', alpha=0.7)
        axes[1, 0].set_xlabel('样本索引')
        axes[1, 0].set_ylabel('动作值')
        axes[1, 0].set_title('动作维度 0: 预测 vs 真实')
        axes[1, 0].legend()
        
        # 预测 vs 真实动作维度 1
        axes[1, 1].plot(results['predictions'][:samples_to_plot, 1], 'b-', label='预测', alpha=0.7)
        axes[1, 1].plot(results['targets'][:samples_to_plot, 1], 'r--', label='真实', alpha=0.7)
        axes[1, 1].set_xlabel('样本索引')
        axes[1, 1].set_ylabel('动作值')
        axes[1, 1].set_title('动作维度 1: 预测 vs 真实')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        # 保存图表
        plot_path = Path(self.config.results_dir) / f"evaluation_{test_env}.png"
        plt.savefig(plot_path, dpi=150)
        self.logger.info(f"图表已保存: {plot_path}")
        
        # 上传图表到 SwanLab
        self.log_image(plot_path, caption=f"环境 {test_env} 评估结果")
        
        plt.close()
    
    def generate_report(self, results: Dict, test_env: str):
        """
        生成评估报告
        
        Args:
            results: 评估结果
            test_env: 测试环境名称
        """
        report_path = Path(self.config.results_dir) / f"evaluation_report_{test_env}.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"ACT 模型零样本评估报告\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"实验名称: {self.config.experiment_name}\n")
            f.write(f"模型路径: {self.model_path}\n")
            f.write(f"测试环境: {test_env}\n")
            f.write(f"评估时间: {pd.Timestamp.now()}\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("评估指标\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"评估样本数: {results['num_samples']}\n\n")
            
            f.write("Action L1 Loss:\n")
            f.write(f"  均值: {results['action_l1_loss_mean']:.6f}\n")
            f.write(f"  标准差: {results['action_l1_loss_std']:.6f}\n")
            f.write(f"  最小值: {np.min(results['action_l1_losses']):.6f}\n")
            f.write(f"  最大值: {np.max(results['action_l1_losses']):.6f}\n\n")
            
            f.write("Action L2 Loss:\n")
            f.write(f"  均值: {results['action_l2_loss_mean']:.6f}\n")
            f.write(f"  标准差: {results['action_l2_loss_std']:.6f}\n")
            f.write(f"  最小值: {np.min(results['action_l2_losses']):.6f}\n")
            f.write(f"  最大值: {np.max(results['action_l2_losses']):.6f}\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("实验设置\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("网络架构:\n")
            f.write(f"  Vision Backbone: {self.config.network_config.vision_backbone}\n")
            f.write(f"  Image Size: {self.config.network_config.image_size}\n")
            f.write(f"  Use VAE: {self.config.network_config.use_vae}\n")
            f.write(f"  Action Chunk Size: {self.config.evaluation_config.eval_action_chunk_size}\n\n")
            
            f.write("=" * 80 + "\n")
        
        self.logger.info(f"报告已保存: {report_path}")


def main():
    """主程序"""
    import argparse
    
    parser = argparse.ArgumentParser(description="ACT 零样本评估脚本")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="训练好的模型路径"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="实验配置文件路径 (可选，将从模型所在目录自动查找)"
    )
    parser.add_argument(
        "--test-env",
        type=str,
        default="D",
        help="测试环境名称"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="评估样本数，-1表示评估所有样本"
    )
    parser.add_argument(
        "--all-samples",
        action="store_true",
        default=False,
        help="评估所有样本（覆盖--num-samples设置）"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="批量评估的批次大小（默认64，用于加速评估）"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="数据集根目录"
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
    
    args = parser.parse_args()
    
    # 创建配置
    if args.config:
        config = ExperimentConfig.load(args.config)
    else:
        # 尝试从模型路径自动查找配置
        model_path = Path(args.model)
        potential_config = model_path.parent.parent / "logs" / "config.json"
        if potential_config.exists():
            print(f"从模型目录加载配置: {potential_config}")
            config = ExperimentConfig.load(str(potential_config))
        else:
            config = ExperimentConfig()
    
    # 优先使用命令行传入的数据目录
    config.data_base_dir = args.data_dir
    
    use_swanlab = args.use_swanlab and not args.no_use_swanlab
    
    # 确定评估样本数
    num_samples = -1 if args.all_samples else args.num_samples
    
    # 评估
    evaluator = ACTEvaluator(args.model, config, use_swanlab=use_swanlab)
    results = evaluator.evaluate_on_dataset(
        args.test_env, 
        num_samples=num_samples,
        batch_size=args.batch_size
    )
    
    # 可视化和报告
    evaluator.visualize_results(results, args.test_env)
    evaluator.generate_report(results, args.test_env)
    
    # 保存结果
    results_json = {
        'num_samples': results['num_samples'],
        'action_l1_loss_mean': float(results['action_l1_loss_mean']),
        'action_l1_loss_std': float(results['action_l1_loss_std']),
        'action_l2_loss_mean': float(results['action_l2_loss_mean']),
        'action_l2_loss_std': float(results['action_l2_loss_std']),
    }
    
    results_path = Path(config.results_dir) / f"evaluation_metrics_{args.test_env}.json"
    with open(results_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print(f"\n评估完成！结果已保存到: {config.results_dir}")


if __name__ == "__main__":
    main()
