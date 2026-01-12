"""
ALPS Modifier - integrates ALPS pruning with llmcompressor.

The ALPSModifier extends SparseGPTModifier from llmcompressor to use
the ALPS algorithm instead of SparseGPT for weight sparsification.

Lifecycle:
    - on_initialize: Register hooks for Hessian accumulation
    - calibrate_module: Accumulate Hessian during forward passes
    - on_sequential_batch_end: Run ALPS sparsification
    - on_finalize: Clean up hooks
"""
from typing import Dict, Optional, Tuple

import torch
from loguru import logger
from pydantic import PrivateAttr

try:
    from compressed_tensors.utils import (
        align_module_device,
        get_execution_device,
        update_offload_parameter,
    )
    from llmcompressor.modifiers.obcq import SparseGPTModifier
    from llmcompressor.modifiers.obcq.sgpt_sparsify import make_empty_hessian
    from llmcompressor.utils.metric_logging import CompressionLogger
except ImportError:
    raise ImportError(
        "llmcompressor is required for ALPSModifier. "
        "Install with: pip install llmcompressor"
    )

from chisel.pruning.alps.sparsify import sparsify_weight
from chisel.utils.hessian import accumulate_hessian

__all__ = ["ALPSModifier"]


class ALPSModifier(SparseGPTModifier):
    """
    Modifier for applying one-shot ALPS pruning to a model.
    
    ALPS (Improved optimization for highly sparse one-shot pruning) uses
    ADMM optimization to find sparse weights that minimize reconstruction
    error on calibration data.
    
    Example YAML:
        ```yaml
        test_stage:
            ALPSModifier:
                sparsity: 0.5
                mask_structure: "2:4"
                sequential_update: True
                dampening_frac: 0.01
        ```
    
    Args:
        sparsity: Target sparsity ratio (fraction of zeros)
        mask_structure: Sparsity pattern. "0:0" for unstructured,
            "N:M" for N:M structured sparsity (e.g., "2:4")
        targets: Layers to prune. "__ALL_PRUNABLE__" for all linear layers
        dampening_frac: Dampening for Hessian diagonal (fraction of mean)
        preserve_sparsity_mask: Keep existing zeros in weights
        verbose: Print debug information
    """
    
    # Modifier arguments
    dampening_frac: Optional[float] = 0.01
    preserve_sparsity_mask: Optional[bool] = False
    verbose: Optional[bool] = False
    
    # ALPS-specific parameters
    alps_rho: Optional[float] = 0.1
    alps_max_iter: Optional[int] = 300
    alps_update_iter: Optional[int] = 3
    alps_switch_iter: Optional[int] = 30
    
    # Private variables
    _num_samples: Dict[torch.nn.Module, int] = PrivateAttr(default_factory=dict)
    _hessians: Dict[torch.nn.Module, torch.Tensor] = PrivateAttr(default_factory=dict)
    
    def calibrate_module(
        self,
        module: torch.nn.Module,
        args: Tuple[torch.Tensor, ...],
        _output: torch.Tensor,
    ):
        """
        Accumulate Hessian information during calibration forward passes.
        
        Called as a forward hook on target modules during calibration.
        """
        # First argument is the input activation
        inp = args[0]
        
        # Initialize Hessian if not present
        if module not in self._num_samples:
            device = get_execution_device(module)
            self._hessians[module] = make_empty_hessian(module, device=device)
            self._num_samples[module] = 0
        
        # Accumulate Hessian with optional offloading
        with self._maybe_onload_hessian(module):
            self._hessians[module], self._num_samples[module] = accumulate_hessian(
                inp,
                module,
                self._hessians[module],
                self._num_samples[module],
            )
    
    def on_sequential_batch_end(self):
        """
        Run ALPS sparsification after calibration data has been processed.
        
        Called by llmcompressor after all calibration batches have been
        forwarded through a layer group.
        """
        for module in list(self._num_samples.keys()):
            name = self._module_names[module]
            sparsity = self._module_sparsities[module]
            num_samples = self._num_samples[module]
            
            logger.info(f"[ALPS] Sparsifying {name} using {num_samples} samples")
            
            with (
                torch.no_grad(),
                align_module_device(module),
                CompressionLogger(module) as comp_logger,
            ):
                loss, sparsified_weight = sparsify_weight(
                    module=module,
                    hessians_dict=self._hessians,
                    sparsity=sparsity,
                    prunen=self._prune_n,
                    prunem=self._prune_m,
                    percdamp=self.dampening_frac,
                    rho=self.alps_rho,
                    max_iter=self.alps_max_iter,
                    update_iter=self.alps_update_iter,
                    switch_iter=self.alps_switch_iter,
                    preserve_sparsity_mask=self.preserve_sparsity_mask,
                    verbose=self.verbose,
                )
                comp_logger.set_loss(loss)
            
            # Update module weight
            update_offload_parameter(module, "weight", sparsified_weight)
            
            # Clean up (Hessian already deleted by sparsify_weight)
            del self._num_samples[module]
