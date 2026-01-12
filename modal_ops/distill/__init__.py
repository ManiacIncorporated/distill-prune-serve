"""Knowledge distillation operations for Modal."""
from modal_ops.distill.supervised import supervised_distill
from modal_ops.distill.on_policy import on_policy_distill
from modal_ops.distill.sequence_level import sequence_level_distill

__all__ = ["supervised_distill", "on_policy_distill", "sequence_level_distill"]
