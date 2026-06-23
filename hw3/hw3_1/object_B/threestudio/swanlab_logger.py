"""
SwanLab PyTorch Lightning Logger for threestudio
"""
import os
from pytorch_lightning.loggers import Logger
from pytorch_lightning.utilities import rank_zero_only
from typing import Optional, Dict, Any


class SwanLabLogger(Logger):
    """SwanLab logger compatible with PyTorch Lightning"""
    
    def __init__(self, project: str = "threestudio", experiment_name: str = "experiment",
                 logdir: str = "./swanlog", **kwargs):
        super().__init__()
        self._project = project
        self._experiment_name = experiment_name
        self._logdir = logdir
        self._kwargs = kwargs
        self._run = None
    
    @property
    def name(self):
        return self._experiment_name
    
    @property
    def version(self):
        return "0.1"
    
    @rank_zero_only
    def log_hyperparams(self, params, *args, **kwargs):
        pass
    
    @rank_zero_only
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        if self._run is None:
            return
        self._run.log(metrics, step=step)
    
    @rank_zero_only
    def log_image(self, key: str, image, step: int = 0, caption: str = ""):
        """Log image to SwanLab"""
        if self._run is None:
            return
        try:
            import swanlab
            self._run.log({key: swanlab.Image(image, caption=caption)}, step=step)
        except Exception:
            pass
    
    @rank_zero_only
    def finalize(self, status: str = "success") -> None:
        if self._run is not None:
            self._run.finish()
    
    @property
    def experiment(self):
        if self._run is not None:
            return self._run
        # Return a dummy object that supports the full interface
        return self
    
    def __getattr__(self, name):
        if self._run is not None:
            return getattr(self._run, name)
        return lambda *args, **kwargs: None