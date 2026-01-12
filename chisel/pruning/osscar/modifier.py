"""
OSSCAR Modifier - structured pruning with llmcompressor integration.

The OSSCARModifier drops entire MLP neurons or attention head groups
to create smaller, faster models while preserving accuracy.

Lifecycle:
    - on_initialize: Register hooks, infer targets from config
    - calibrate_module: Accumulate Hessian during forward passes
    - on_sequential_batch_end: Run structured pruning
    - on_finalize: Clean up
"""
import warnings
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
    from llmcompressor.core import State
    from llmcompressor.modifiers.obcq.base import SparseGPTModifier
    from llmcompressor.modifiers.obcq.sgpt_sparsify import make_empty_hessian
    from llmcompressor.pipelines.basic import run_pipeline as run_basic
    from llmcompressor.pipelines.layer_sequential import run_pipeline as run_layer_sequential
    from llmcompressor.pipelines.sequential import run_pipeline as run_sequential
    from llmcompressor.utils.metric_logging import CompressionLogger
    from llmcompressor.utils.pytorch.module import (
        get_layers,
        get_no_split_params,
        get_prunable_layers,
        match_targets,
    )
except ImportError:
    raise ImportError(
        "llmcompressor is required for OSSCARModifier. "
        "Install with: pip install llmcompressor"
    )

from chisel.pruning.osscar.helpers import DOWN_PROJ_KEYWORDS, O_PROJ_KEYWORDS, is_keyword_layer
from chisel.pruning.osscar.sparsify import accumulate_hessian, sparsify_weight

__all__ = ["OSSCARModifier"]


class OSSCARModifier(SparseGPTModifier):
    """
    Modifier for applying one-shot OSSCAR structured pruning.
    
    OSSCAR drops entire MLP neurons or attention groups using
    combinatorial optimization to minimize reconstruction error.
    
    Args:
        num_drop_mlp_neuron: Number of MLP intermediate neurons to drop per layer
        num_drop_attn_group: Number of attention KV groups to drop per layer
        dampening_frac: Dampening for Hessian diagonal
        update_iter_mlp: Refinement iterations for MLP pruning
        update_iter_attn: Refinement iterations for attention pruning
    """
    
    # Modifier arguments
    num_drop_mlp_neuron: int = 128
    num_drop_attn_group: int = 0
    update_iter_mlp: Optional[int] = 1
    update_iter_attn: Optional[int] = 1
    dampening_frac: Optional[float] = 0.01
    
    # Dummy sparsity (required by parent but not used)
    sparsity: Optional[float] = 0
    
    # Private variables
    _num_samples: Dict[torch.nn.Module, int] = PrivateAttr(default_factory=dict)
    _hessians: Dict[torch.nn.Module, torch.Tensor] = PrivateAttr(default_factory=dict)
    _module_names: Dict[torch.nn.Module, str] = PrivateAttr(default_factory=dict)
    _module_num_cin: Dict[torch.nn.Module, int] = PrivateAttr(default_factory=dict)
    _module_num_keep: Dict[torch.nn.Module, int] = PrivateAttr(default_factory=dict)
    _module_update_iter: Dict[torch.nn.Module, int] = PrivateAttr(default_factory=dict)
    _intermediate_size: int = PrivateAttr(default_factory=int)
    _num_key_value_heads: int = PrivateAttr(default_factory=int)
    
    def get_targets(self):
        """Infer target layers based on what we're pruning."""
        self.targets = []
        if self.num_drop_mlp_neuron > 0:
            self.targets.append("re:.*down_proj.weight")
        if self.num_drop_attn_group > 0:
            self.targets.append("re:.*o_proj.weight")
    
    def on_initialize(self, state: "State", **kwargs) -> bool:
        """Initialize and run OSSCAR pruning."""
        model: torch.nn.Module = state.model
        dataloader = state.data.calib
        
        # Infer targets
        self.sequential_targets = get_no_split_params(model)
        self.get_targets()
        target_layers = get_layers(self.targets, model)
        
        # Get model config
        self._intermediate_size = state.model.config.intermediate_size
        assert self._intermediate_size > self.num_drop_mlp_neuron, (
            f"num_drop_mlp_neuron ({self.num_drop_mlp_neuron}) must be less than "
            f"intermediate_size ({self._intermediate_size})"
        )
        
        self._num_key_value_heads = state.model.config.num_key_value_heads
        assert self._num_key_value_heads > self.num_drop_attn_group, (
            f"num_drop_attn_group ({self.num_drop_attn_group}) must be less than "
            f"num_key_value_heads ({self._num_key_value_heads})"
        )
        
        # Register hooks on target layers
        for layer_name, layer in target_layers.items():
            for name, module in get_prunable_layers(layer).items():
                name = f"{layer_name}.{name}"
                
                if match_targets(name, self.ignore)[0]:
                    continue
                
                if isinstance(module, torch.nn.Embedding):
                    continue
                
                if name.endswith("lm_head"):
                    logger.warning(
                        "`lm_head` pruning not recommended. Add to ignore list if unintentional."
                    )
                
                # Determine pruning config based on layer type
                if is_keyword_layer(name, DOWN_PROJ_KEYWORDS):
                    num_keep = self._intermediate_size - self.num_drop_mlp_neuron
                    num_cin = self._intermediate_size
                    update_iter = self.update_iter_mlp
                elif is_keyword_layer(name, O_PROJ_KEYWORDS):
                    num_keep = self._num_key_value_heads - self.num_drop_attn_group
                    num_cin = self._num_key_value_heads
                    update_iter = self.update_iter_attn
                else:
                    continue
                
                self._module_names[module] = name
                self._module_num_keep[module] = num_keep
                self._module_num_cin[module] = num_cin
                self._module_update_iter[module] = update_iter
                self.register_hook(module, self.calibrate_module, "forward")
        
        # Run calibration pipeline
        model_name = state.model.__class__.__name__
        input_names = dataloader.dataset.column_names
        unfixable_errors = (torch.OutOfMemoryError, torch._C._LinAlgError)
        
        try:
            run_sequential(state.model, state.data.calib, self.sequential_targets, self.ignore, self)
            return True
        except Exception as e:
            if isinstance(e, torch.fx.proxy.TraceError):
                warnings.warn(f"Failed to trace {model_name} with inputs {input_names}")
            if isinstance(e, unfixable_errors):
                raise
            
            warnings.warn("Falling back to layer_sequential pipeline")
            try:
                run_layer_sequential(state.model, state.data.calib, self.sequential_targets, self)
                return True
            except Exception as e:
                if isinstance(e, TypeError):
                    warnings.warn(f"{model_name} fails layer-wise assumptions")
                if isinstance(e, unfixable_errors):
                    raise
                
                warnings.warn("Falling back to basic pipeline (may use more memory)")
                run_basic(state.model, state.data.calib, self)
                return True
    
    def calibrate_module(
        self,
        module: torch.nn.Module,
        args: Tuple[torch.Tensor, ...],
        _output: torch.Tensor,
    ):
        """Accumulate Hessian during calibration."""
        inp = args[0]
        
        if module not in self._num_samples:
            device = get_execution_device(module)
            self._hessians[module] = make_empty_hessian(module, device=device)
            self._num_samples[module] = 0
        
        with self._maybe_onload_hessian(module):
            self._hessians[module], self._num_samples[module] = accumulate_hessian(
                inp, module, self._hessians[module], self._num_samples[module]
            )
    
    def on_sequential_batch_end(self):
        """Run structured pruning after calibration."""
        for module in list(self._num_samples.keys()):
            name = self._module_names[module]
            num_cin = self._module_num_cin[module]
            num_keep = self._module_num_keep[module]
            update_iter = self._module_update_iter[module]
            num_samples = self._num_samples[module]
            
            logger.info(f"[OSSCAR] Sparsifying {name} using {num_samples} samples")
            
            with (
                torch.no_grad(),
                align_module_device(module),
                CompressionLogger(module) as comp_logger,
            ):
                loss, sparsified_weight = sparsify_weight(
                    module=module,
                    hessians_dict=self._hessians,
                    num_cin=num_cin,
                    num_keep=num_keep,
                    update_iter=update_iter,
                    percdamp=self.dampening_frac,
                )
                comp_logger.set_loss(loss)
            
            update_offload_parameter(module, "weight", sparsified_weight)
            del self._num_samples[module]
    
    def on_finalize(self, state: State, **kwargs) -> bool:
        """Clean up after pruning."""
        self.remove_hooks()
        self._hessians = dict()
        self._num_samples = dict()
        self._module_names = dict()
        self._module_num_cin = dict()
        self._module_num_keep = dict()
        self._module_update_iter = dict()
        return True
