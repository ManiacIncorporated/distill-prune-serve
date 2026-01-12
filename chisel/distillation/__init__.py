"""
Knowledge distillation module.

Provides loss functions and training utilities for distilling knowledge
from large teacher models to smaller student models.

Supported loss types:
- forward_kl: Forward KL divergence
- reverse_kl: Reverse KL divergence  
- js: Jensen-Shannon divergence
- combined_kl: Combined forward + reverse KL
- tvd: Total Variation Distance
- skl: Skew KL divergence
- fljsd: Fused Linear JSD (with Liger kernel)

Sampling methods:
- supervised: Use ground truth labels
- on-policy: Student generates, teacher scores
- sequence-level: Teacher generates completions
"""
from chisel.distillation.config import DistillTrainingConfig
from chisel.distillation.losses import (
    DISTILL_LOSS_MAP,
    ForwardKLDiv,
    ReverseKLDiv,
    JSDiv,
    CombinedKLDiv,
    TVDist,
    SkewKLDiv,
    get_distill_loss,
)

__all__ = [
    "DistillTrainingConfig",
    "DISTILL_LOSS_MAP",
    "ForwardKLDiv",
    "ReverseKLDiv",
    "JSDiv",
    "CombinedKLDiv",
    "TVDist",
    "SkewKLDiv",
    "get_distill_loss",
]
