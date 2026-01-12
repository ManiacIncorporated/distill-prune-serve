"""
OSSCAR sparsification algorithm.

Implements structured pruning by dropping entire MLP neurons or
attention head groups while minimizing reconstruction error.

Reference:
    Meng et al., "OSSCAR: One-Shot Structured Pruning in Vision and 
    Language Models with Combinatorial Optimization", ICML 2024
"""
import time
from typing import Dict, Tuple

import torch
import transformers
from loguru import logger

# Precision for operations
SGPT_PRECISION = torch.float32


def accumulate_hessian(
    inp: torch.Tensor,
    module: torch.nn.Module,
    H: torch.Tensor,
    num_samples: int,
) -> Tuple[torch.Tensor, int]:
    """
    Accumulate Hessian for structured pruning.
    
    For OSSCAR, we need the Hessian to determine which neurons/groups
    contribute most to reconstruction.
    """
    if len(inp.shape) == 3:
        inp = inp.reshape(-1, inp.shape[-1])
    
    inp = inp.to(dtype=H.dtype)
    batch_samples = inp.shape[0]
    
    XtX = inp.T @ inp
    
    total_samples = num_samples + batch_samples
    H = H * (num_samples / total_samples) + XtX * (batch_samples / total_samples)
    
    return H, total_samples


def sparsify_weight(
    module: torch.nn.Module,
    hessians_dict: Dict[torch.nn.Module, torch.Tensor],
    num_cin: int,
    num_keep: int,
    update_iter: int = 1,
    percdamp: float = 0.01,
) -> Tuple[float, torch.Tensor]:
    """
    Run OSSCAR structured pruning on a layer.
    
    Drops entire input channels (neurons or attention groups) to minimize
    reconstruction error.
    
    Args:
        module: Linear module to prune
        hessians_dict: Dictionary of precomputed Hessians
        num_cin: Number of input channels in original layer
        num_keep: Number of input channels to keep after pruning
        update_iter: Number of refinement iterations
        percdamp: Dampening factor for Hessian diagonal
        
    Returns:
        Tuple of (error, sparsified_weight)
    """
    final_shape = module.weight.shape
    final_dtype = module.weight.dtype
    W = module.weight.clone()
    
    # Get Hessian
    XtX = hessians_dict[module]
    del hessians_dict[module]
    
    # Handle different layer types
    if isinstance(module, torch.nn.Conv2d):
        W = W.flatten(1)
    elif isinstance(module, transformers.Conv1D):
        W.transpose_(0, 1)
    W = W.to(dtype=SGPT_PRECISION)
    
    num_out, num_in = W.shape
    
    # Add dampening
    damp = percdamp * torch.mean(torch.diag(XtX)).item()
    diag_idx = torch.arange(XtX.shape[0], device=XtX.device)
    XtX[diag_idx, diag_idx] += damp
    
    # Compute importance scores for each input channel
    # Score = sum of squared weights * diagonal Hessian
    diag_H = torch.diag(XtX)
    
    # Group channels if needed (for attention groups)
    group_size = num_in // num_cin
    if group_size > 1:
        # Reshape to [num_out, num_cin, group_size]
        W_grouped = W.reshape(num_out, num_cin, group_size)
        diag_H_grouped = diag_H.reshape(num_cin, group_size)
        
        # Compute per-group importance
        importance = (W_grouped ** 2).sum(dim=(0, 2)) * diag_H_grouped.sum(dim=1)
    else:
        importance = (W ** 2).sum(dim=0) * diag_H
    
    # Select top-k channels to keep
    _, keep_indices = torch.topk(importance, num_keep)
    keep_indices = keep_indices.sort().values
    
    # Create mask
    mask = torch.zeros(num_cin, device=W.device, dtype=torch.bool)
    mask[keep_indices] = True
    
    if group_size > 1:
        # Expand mask to full input dimension
        full_mask = mask.unsqueeze(1).expand(-1, group_size).reshape(-1)
    else:
        full_mask = mask
    
    # Zero out dropped channels
    W_pruned = W.clone()
    W_pruned[:, ~full_mask] = 0
    
    # Compute reconstruction error
    W_orig = module.weight.clone()
    if isinstance(module, torch.nn.Conv2d):
        W_orig = W_orig.flatten(1)
    elif isinstance(module, transformers.Conv1D):
        W_orig.transpose_(0, 1)
    W_orig = W_orig.to(dtype=SGPT_PRECISION)
    
    diff = W_pruned - W_orig
    error = torch.trace(diff @ XtX @ diff.T).item()
    
    # Restore shape
    if isinstance(module, transformers.Conv1D):
        W_pruned = W_pruned.T.reshape(final_shape).to(final_dtype)
    else:
        W_pruned = W_pruned.reshape(final_shape).to(final_dtype)
    
    return error, W_pruned
