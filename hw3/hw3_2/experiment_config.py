#!/usr/bin/env python3
"""
实验配置管理
"""

from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional
from pathlib import Path
import json


@dataclass
class NetworkConfig:
    """网络架构配置"""
    # Vision backbone
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str = "ResNet18_Weights.IMAGENET1K_V1"
    backbone_freeze_steps: int = 0
    
    # Transformer encoder
    num_encoder_layers: int = 4
    encoder_hidden_size: int = 512
    encoder_num_heads: int = 8
    encoder_ffn_dim: int = 2048
    
    # Action decoder
    num_decoder_layers: int = 2
    decoder_hidden_size: int = 512
    decoder_num_heads: int = 8
    decoder_ffn_dim: int = 2048
    
    # VAE for action
    use_vae: bool = True
    latent_dim: int = 32
    vae_hidden_dim: int = 256
    
    # Input/Output dimensions
    image_size: int = 224
    num_cameras: int = 2
    action_dim: int = 7
    state_dim: int = 15


@dataclass
class TrainingConfig:
    """训练超参数配置 - 优化版本"""
    # Basic training settings
    num_epochs: int = 50
    batch_size: int = 32  # 优化：增大batch_size提高GPU利用率
    num_workers: int = 8  # 优化：增加数据加载workers
    pin_memory: bool = True
    
    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # "adamw", "adam", "sgd"
    warmup_steps: int = 1000
    
    # Loss function weights
    l1_loss_weight: float = 1.0
    kl_loss_weight: float = 0.01
    consistency_loss_weight: float = 0.0
    
    # Action chunking
    action_chunk_size: int = 10
    
    # Regularization
    dropout_rate: float = 0.1
    gradient_clip_norm: float = 1.0
    
    # Training dynamics
    mixed_precision: bool = True  # 优化：默认启用混合精度
    use_ema: bool = False
    ema_decay: float = 0.9999


@dataclass
class EvaluationConfig:
    """评估配置"""
    # Zero-shot evaluation
    eval_action_chunk_size: int = 10
    eval_horizon: int = 10
    eval_num_rollouts: int = 5
    
    # Metrics
    compute_action_l1: bool = True
    compute_success_rate: bool = True
    compute_trajectory_similarity: bool = True
    
    # Visualization
    save_video_rollouts: bool = True
    num_videos_to_save: int = 3


@dataclass
class ExperimentConfig:
    """完整的实验配置"""
    # Experiment metadata
    experiment_name: str = "act_calvin"
    experiment_id: str = ""  # Will be auto-generated
    description: str = ""
    
    # Dataset
    environments: List[str] = field(default_factory=list)  # e.g., ["A", "B", "C"]
    test_environment: str = "D"
    data_base_dir: str = "./data"
    
    # Configuration modules
    network_config: NetworkConfig = field(default_factory=NetworkConfig)
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation_config: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    # Experiment control
    device: str = "cuda"
    seed: int = 42
    deterministic: bool = True
    
    # Output directories
    output_base_dir: str = "./outputs"
    checkpoint_dir: Optional[str] = None
    logs_dir: Optional[str] = None
    results_dir: Optional[str] = None
    
    # Logging and monitoring
    use_swanlab: bool = True
    swanlab_project: str = "act_calvin_experiments"
    log_frequency: int = 50
    eval_frequency: int = 500
    save_checkpoint_frequency: int = 1000  # 优化：减少checkpoint保存频率，降低IO开销
    
    def _resolve_project_root(self) -> Path:
        """智能解析项目根目录：优先使用脚本所在目录，其次使用当前工作目录"""
        # 尝试从项目根目录的标志性文件推断
        import inspect
        try:
            # 获取调用方的脚本路径
            caller_frame = inspect.stack()[-1]
            caller_file = Path(caller_frame.filename).resolve()
            # 向上查找直到找到包含 README.md 的目录（项目根目录）
            for parent in [caller_file.parent, *caller_file.parents]:
                if (parent / "README.md").exists() or (parent / "train.py").exists():
                    return parent
        except Exception:
            pass
        # 回退到当前工作目录
        return Path.cwd()
    
    def _resolve_path(self, path_str: str) -> str:
        """将相对路径解析为基于项目根目录的绝对路径"""
        path = Path(path_str)
        if path.is_absolute():
            return str(path)
        # 基于项目根目录解析相对路径
        project_root = self._resolve_project_root()
        return str((project_root / path).resolve())
    
    def __post_init__(self):
        """后处理：生成输出目录"""
        if not self.experiment_id:
            import datetime
            self.experiment_id = f"{self.experiment_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 解析所有路径为绝对路径（基于项目根目录）
        self.data_base_dir = self._resolve_path(self.data_base_dir)
        self.output_base_dir = self._resolve_path(self.output_base_dir)
        
        # 创建输出目录
        self.checkpoint_dir = f"{self.output_base_dir}/{self.experiment_id}/checkpoints"
        self.logs_dir = f"{self.output_base_dir}/{self.experiment_id}/logs"
        self.results_dir = f"{self.output_base_dir}/{self.experiment_id}/results"
        
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.logs_dir).mkdir(parents=True, exist_ok=True)
        Path(self.results_dir).mkdir(parents=True, exist_ok=True)
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)
    
    def save(self, filepath: str):
        """保存配置到JSON文件"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        print(f"配置已保存: {filepath}")
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'ExperimentConfig':
        """从字典加载配置"""
        # 处理嵌套的配置对象
        network_cfg = NetworkConfig(**config_dict.pop("network_config", {}))
        training_cfg = TrainingConfig(**config_dict.pop("training_config", {}))
        eval_cfg = EvaluationConfig(**config_dict.pop("evaluation_config", {}))
        
        return cls(
            network_config=network_cfg,
            training_config=training_cfg,
            evaluation_config=eval_cfg,
            **config_dict
        )
    
    @classmethod
    def load(cls, filepath: str) -> 'ExperimentConfig':
        """从JSON文件加载配置"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)


# 预定义的实验配置

def get_config_single_env(env_name: str = "A") -> ExperimentConfig:
    """获取单一环境训练配置 - 优化版本"""
    config = ExperimentConfig()
    config.experiment_name = f"act_calvin_{env_name}_only"
    config.environments = [env_name]
    config.test_environment = "D"
    config.training_config.num_epochs = 50
    config.training_config.batch_size = 32  # 优化：更大的batch_size
    config.training_config.num_workers = 8  # 优化：更多workers
    config.training_config.learning_rate = 1e-4
    config.training_config.mixed_precision = True  # 启用混合精度
    config.save_checkpoint_frequency = 1000  # 优化：减少IO开销
    config.use_swanlab = True
    
    return config


def get_config_multi_env(env_names: List[str] = None) -> ExperimentConfig:
    """获取多环境联合训练配置 - 优化版本"""
    if env_names is None:
        env_names = ["A", "B", "C"]
    
    config = ExperimentConfig()
    config.experiment_name = f"act_calvin_{''.join(env_names)}_combined"
    config.environments = env_names
    config.test_environment = "D"
    config.training_config.num_epochs = 50
    config.training_config.batch_size = 32  # 优化：更大的batch_size
    config.training_config.num_workers = 8  # 优化：更多workers
    config.training_config.learning_rate = 1e-4
    config.training_config.mixed_precision = True  # 启用混合精度
    config.save_checkpoint_frequency = 1000  # 优化：减少IO开销
    config.use_swanlab = True
    
    return config


if __name__ == "__main__":
    # 测试配置
    cfg_single = get_config_single_env("A")
    print("单一环境配置:")
    print(f"  实验名称: {cfg_single.experiment_name}")
    print(f"  训练环境: {cfg_single.environments}")
    print(f"  测试环境: {cfg_single.test_environment}")
    print(f"  学习率: {cfg_single.training_config.learning_rate}")
    
    cfg_multi = get_config_multi_env(["A", "B", "C"])
    print("\n多环境配置:")
    print(f"  实验名称: {cfg_multi.experiment_name}")
    print(f"  训练环境: {cfg_multi.environments}")
    print(f"  测试环境: {cfg_multi.test_environment}")
