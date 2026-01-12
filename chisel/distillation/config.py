"""
Distillation configuration.

Configuration dataclass for knowledge distillation training, including
loss function settings, sampling methods, and training hyperparameters.
"""
from dataclasses import dataclass, field
from typing import Literal, List

from chisel.distillation.losses import DISTILL_LOSS_MAP


@dataclass
class DistillTrainingConfig:
    """
    Configuration for knowledge distillation training.
    
    Supports multiple distillation strategies:
    - supervised: Use ground truth labels
    - on-policy: Student generates, teacher scores
    - sequence-level: Teacher generates responses
    
    Example:
        ```python
        config = DistillTrainingConfig(
            enable_distill=True,
            teacher_model_path="/path/to/teacher",
            temperature=1.0,
            distillation_loss_ratio=0.9,
            distill_loss="forward_kl",
            sample_method="on-policy",
        )
        ```
    """
    
    # Enable distillation
    enable_distill: bool = False
    teacher_model_path: str = ""
    
    # Loss settings
    temperature: float = 1.0
    distillation_loss_ratio: float = 0.9
    distill_loss: str = "forward_kl"
    compile_distill_loss: bool = False
    
    # Loss-specific parameters
    forward_ratio: float = 0.5  # For combined_kl
    js_beta: float = 0.5  # For JSD
    skl_alpha: float = 0.1  # For Skew KL
    tvd_log_scale: bool = False  # For TVD
    
    # Validation
    val_include_distill_loss: bool = False
    
    # Sampling settings
    sample_method: Literal["supervised", "on-policy", "sequence-level"] = "supervised"
    sample_fraction: float = 1.0
    max_new_tokens: int = 100
    sample_temperature: float = 0.8
    include_prompt_loss: bool = False
    
    def __post_init__(self):
        if self.enable_distill:
            assert self.teacher_model_path, "teacher_model_path required for distillation"
            assert self.distill_loss in DISTILL_LOSS_MAP, (
                f"Unknown loss: {self.distill_loss}. Available: {list(DISTILL_LOSS_MAP.keys())}"
            )
            assert 0.0 <= self.distillation_loss_ratio <= 1.0
            assert self.temperature > 0.0
            assert 0.0 <= self.sample_fraction <= 1.0
            assert self.max_new_tokens > 0
            assert self.sample_temperature > 0.0
            
            if self.distill_loss == "js":
                assert 0.0 <= self.js_beta <= 1.0
            if self.distill_loss == "combined_kl":
                assert 0.0 < self.forward_ratio < 1.0
    
    @property
    def distill_loss_kwargs(self):
        """Get kwargs for loss function initialization."""
        return {
            "temperature": self.temperature,
            "forward_ratio": self.forward_ratio,
            "beta": self.js_beta,
            "alpha": self.skl_alpha,
            "log_scale": self.tvd_log_scale,
        }
