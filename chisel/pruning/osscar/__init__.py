"""
OSSCAR structured pruning module.

OSSCAR (One-Shot Structured Pruning with Combinatorial Optimization) drops
entire MLP neurons or attention groups for faster inference.

Reference:
    Meng et al., "OSSCAR: One-Shot Structured Pruning in Vision and 
    Language Models with Combinatorial Optimization", ICML 2024
"""
from chisel.pruning.osscar.modifier import OSSCARModifier
from chisel.pruning.osscar.sparsify import sparsify_weight
from chisel.pruning.osscar.helpers import cleanup_after_prune, pack

__all__ = ["OSSCARModifier", "sparsify_weight", "cleanup_after_prune", "pack"]
