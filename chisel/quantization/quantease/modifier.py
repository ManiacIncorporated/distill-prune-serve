"""
QuantEase Modifier - integrates QuantEase with llmcompressor.

The QuantEaseModifier extends GPTQModifier to use QuantEase's coordinate
descent refinement after GPTQ initialization.
"""
from typing import Dict, List, Optional, Union

import torch
from loguru import logger
from pydantic import PrivateAttr

try:
    from compressed_tensors.quantization.quant_args import ActivationOrdering
    from compressed_tensors.utils import (
        align_module_device,
        getattr_chain,
        update_offload_parameter,
    )
    from llmcompressor.modifiers.quantization.gptq import GPTQModifier
    from llmcompressor.utils.metric_logging import CompressionLogger
except ImportError:
    raise ImportError(
        "llmcompressor is required for QuantEaseModifier. "
        "Install with: pip install llmcompressor"
    )

from chisel.quantization.quantease.quantize import quantize_module

__all__ = ["QuantEaseModifier"]


class QuantEaseModifier(GPTQModifier):
    """
    Modifier for applying QuantEase quantization.
    
    Uses GPTQ initialization followed by coordinate descent refinement
    for improved quantization accuracy.
    
    Example YAML:
        ```yaml
        test_stage:
            QuantEaseModifier:
                sequential_update: True
                dampening_frac: 0.01
                block_size: 128
                config_groups:
                    group_0:
                        targets: ["Linear"]
                        input_activations: null
                        output_activations: null
                        weights:
                            num_bits: 4
                            type: "int"
                            symmetric: true
                            strategy: "group"
                            group_size: 128
        ```
    
    Args:
        block_size: GPTQ block size for column processing
        dampening_frac: Hessian diagonal dampening factor
        do_gptq: Use GPTQ initialization (recommended)
        num_iter: Number of QuantEase refinement iterations
    """
    
    block_size: int = 128
    dampening_frac: Optional[float] = 0.01
    do_gptq: bool = True
    num_iter: int = 3
    sequential_targets: Union[str, List[str], None] = None
    actorder: Optional[ActivationOrdering] = None
    offload_hessians: bool = False
    
    _module_names: Dict[torch.nn.Module, str] = PrivateAttr(default_factory=dict)
    _hessians: Dict[torch.nn.Module, torch.Tensor] = PrivateAttr(default_factory=dict)
    _num_samples: Dict[torch.nn.Module, int] = PrivateAttr(default_factory=dict)
    
    def on_sequential_batch_end(self):
        """Quantize modules after calibration."""
        for module in list(self._num_samples.keys()):
            name = self._module_names[module]
            num_samples = self._num_samples[module]
            quant_args = getattr_chain(module, "quantization_scheme.weights")
            
            logger.info(f"[QuantEase] Quantizing {name} using {num_samples} samples")
            
            with (
                torch.no_grad(),
                align_module_device(module),
                self._maybe_onload_hessian(module),
                CompressionLogger(module) as comp_logger,
            ):
                loss, quantized_weight, scale, zero_point, g_idx = quantize_module(
                    module=module,
                    quant_args=quant_args,
                    hessians_dict=self._hessians,
                    nsamples=num_samples,
                    blocksize=self.block_size,
                    percdamp=self.dampening_frac,
                    do_gptq=self.do_gptq,
                    num_iter=self.num_iter,
                )
                comp_logger.set_loss(loss)
            
            # Update module parameters
            update_offload_parameter(module, "weight", quantized_weight)
            update_offload_parameter(module, "weight_scale", scale)
            update_offload_parameter(module, "weight_zero_point", zero_point)
            if g_idx is not None:
                update_offload_parameter(module, "weight_g_idx", g_idx)
            
            del self._num_samples[module]
