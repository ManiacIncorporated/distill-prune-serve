"""Modal operations for model compression."""
from modal_ops.oneshot import alps_prune, osscar_prune, quantease_quantize
from modal_ops.distill import supervised_distill, on_policy_distill, sequence_level_distill

__all__ = [
    "alps_prune",
    "osscar_prune", 
    "quantease_quantize",
    "supervised_distill",
    "on_policy_distill",
    "sequence_level_distill",
]
