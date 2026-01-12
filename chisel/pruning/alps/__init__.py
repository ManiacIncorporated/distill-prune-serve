"""
ALPS pruning module.

ALPS (Improved optimization for highly sparse one-shot pruning) is an
algorithm for pruning large language models with minimal accuracy loss.

Reference:
    Meng et al., "Alps: Improved optimization for highly sparse one-shot 
    pruning for large language models", NeurIPS 2024
"""
from chisel.pruning.alps.modifier import ALPSModifier
from chisel.pruning.alps.sparsify import sparsify_weight, L0_proj, cg_batch

__all__ = ["ALPSModifier", "sparsify_weight", "L0_proj", "cg_batch"]
