"""
Hessian accumulation utilities.

Shared utilities for accumulating Hessian (X^T X) information during
calibration passes, used by ALPS, OSSCAR, and QuantEase.
"""
from typing import Tuple

import torch


def accumulate_hessian(
    inp: torch.Tensor,
    module: torch.nn.Module,
    H: torch.Tensor,
    num_samples: int,
) -> Tuple[torch.Tensor, int]:
    """
    Accumulate Hessian information from input activations.
    
    Computes a running average of X^T X where X is the input activation
    matrix. This is used to estimate the second-order information needed
    for pruning and quantization.
    
    Args:
        inp: Input activation tensor [batch, seq, hidden] or [batch, hidden]
        module: The module being calibrated
        H: Current Hessian estimate
        num_samples: Number of samples accumulated so far
        
    Returns:
        Tuple of (updated_hessian, updated_num_samples)
    """
    # Handle different input shapes
    if len(inp.shape) == 3:
        # [batch, seq, hidden] -> [batch * seq, hidden]
        inp = inp.reshape(-1, inp.shape[-1])
    elif len(inp.shape) == 4:
        # Conv2d input [batch, channels, h, w] -> [batch * h * w, channels]
        inp = inp.permute(0, 2, 3, 1).reshape(-1, inp.shape[1])
    
    inp = inp.to(dtype=H.dtype)
    
    # Number of tokens/patches in this batch
    batch_samples = inp.shape[0]
    
    # Compute X^T X for this batch
    if hasattr(module, "weight") and module.weight is not None:
        # For linear layers, we compute input covariance
        XtX = inp.T @ inp
    else:
        XtX = inp.T @ inp
    
    # Running average update
    # H = (num_samples * H + batch_samples * XtX) / (num_samples + batch_samples)
    # Equivalent to: H = H + (XtX - H) * batch_samples / (num_samples + batch_samples)
    total_samples = num_samples + batch_samples
    H = H * (num_samples / total_samples) + XtX * (batch_samples / total_samples)
    
    return H, total_samples


def make_empty_hessian(
    module: torch.nn.Module,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create an empty Hessian matrix for a module.
    
    Args:
        module: The module to create Hessian for
        device: Device to create tensor on
        dtype: Data type for Hessian
        
    Returns:
        Zero-initialized Hessian tensor
    """
    if hasattr(module, "weight"):
        # Get input dimension
        if isinstance(module, torch.nn.Linear):
            in_features = module.in_features
        elif isinstance(module, torch.nn.Conv2d):
            in_features = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
        else:
            # Try to infer from weight shape
            in_features = module.weight.shape[1]
    else:
        raise ValueError(f"Cannot determine input features for module {type(module)}")
    
    return torch.zeros(in_features, in_features, device=device, dtype=dtype)
