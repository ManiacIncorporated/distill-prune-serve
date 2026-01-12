"""
QuantEase quantization algorithm.

Implements weight quantization using GPTQ initialization followed by
QuantEase coordinate descent refinement.

Reference:
    Behdin et al., "QuantEase: Optimization-based quantization for 
    language models", arXiv 2023
"""
import time
from copy import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import transformers
from loguru import logger

try:
    from compressed_tensors.quantization import (
        ActivationOrdering,
        QuantizationArgs,
        QuantizationStrategy,
        fake_quantize,
    )
    from llmcompressor.observers.base import Observer
    from llmcompressor.pytorch.utils.helpers import tensor_sparsity
    from llmcompressor.modifiers.utils import SPARSITY_THRESHOLD
except ImportError:
    raise ImportError(
        "llmcompressor and compressed-tensors are required for QuantEase. "
        "Install with: pip install llmcompressor compressed-tensors"
    )

__all__ = ["quantize_module"]

# Precision for GPTQ operations
GPTQ_PRECISION = torch.float32


@dataclass
class AllQuantizationArgs:
    """Container for quantization arguments."""
    strategy: QuantizationStrategy
    scale: torch.Tensor
    zero_point: torch.Tensor
    quant_args: QuantizationArgs
    g_idx: Optional[torch.Tensor]
    preserve_zeros: bool
    W_nz_mask: Optional[torch.Tensor]


def _apply_activation_ordering(
    W: torch.Tensor,
    H: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reorder columns by Hessian diagonal (activation ordering).
    
    Returns:
        Tuple of (reordered_W, reordered_H, permutation)
    """
    diag = torch.diag(H)
    perm = torch.argsort(diag, descending=True)
    W = W[:, perm]
    H = H[perm][:, perm]
    return W, H, perm


def quantize_single_weight(
    q: torch.Tensor,
    column_idx: int,
    all_args: AllQuantizationArgs,
) -> torch.Tensor:
    """Quantize a single column of weights."""
    if all_args.strategy == QuantizationStrategy.TENSOR:
        q = fake_quantize(q, all_args.scale, all_args.zero_point, all_args.quant_args)
    
    elif all_args.strategy == QuantizationStrategy.CHANNEL:
        q = fake_quantize(
            q,
            all_args.scale[:, 0],
            all_args.zero_point[:, 0],
            all_args.quant_args,
        )
    
    elif all_args.strategy == QuantizationStrategy.GROUP:
        group_index = all_args.g_idx[column_idx]
        altered_qargs = copy(all_args.quant_args)
        altered_qargs.strategy = QuantizationStrategy.CHANNEL
        q = fake_quantize(
            q,
            all_args.scale[:, group_index],
            all_args.zero_point[:, group_index],
            altered_qargs,
        )
    else:
        raise ValueError(f"Unsupported quantization strategy: {all_args.strategy}")
    
    return q


def gptq(
    H: torch.Tensor,
    W: torch.Tensor,
    blocksize: int,
    all_args: AllQuantizationArgs,
) -> torch.Tensor:
    """
    GPTQ quantization initialization.
    
    Processes weights column-by-column (or in blocks), quantizing each
    and propagating the error to remaining columns.
    """
    # Compute inverse Hessian via Cholesky
    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    
    del H
    columns = W.shape[1]
    
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        
        if all_args.preserve_zeros:
            W1_nz_mask = all_args.W_nz_mask[:, i1:i2]
        
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = w.clone()
            
            q = quantize_single_weight(q, i1 + i, all_args)
            Q1[:, i] = q
            
            err1 = (w - q) / d
            w1_err = err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            
            if all_args.preserve_zeros:
                W1[:, i:] -= w1_err * W1_nz_mask[:, i:]
            else:
                W1[:, i:] -= w1_err
            
            Err1[:, i] = err1
        
        W[:, i1:i2] = Q1
        
        w_err = Err1.matmul(Hinv[i1:i2, i2:])
        if all_args.preserve_zeros:
            W[:, i2:] -= w_err * all_args.W_nz_mask[:, i2:]
        else:
            W[:, i2:] -= w_err
    
    return W


def quantease(
    W_hat: torch.Tensor,
    W: torch.Tensor,
    H: torch.Tensor,
    num_iter: int,
    nsamples: int,
    all_args: AllQuantizationArgs,
) -> torch.Tensor:
    """
    QuantEase coordinate descent refinement.
    
    Refines GPTQ initialization by iteratively updating each column
    while keeping others fixed.
    """
    num_columns = W.shape[1]
    diag_Sigma = torch.diagonal(H, 0)
    
    norm_Sigma = torch.div(H, diag_Sigma)
    P = torch.matmul(W, norm_Sigma)
    norm_Sigma.fill_diagonal_(0)
    norm_Sigma = norm_Sigma.t()
    
    for _ in range(num_iter):
        delta_W_hat = W_hat.clone().t()
        P_hat = torch.matmul(norm_Sigma, delta_W_hat).t()
        
        for j in range(num_columns):
            u = P[:, j] - P_hat[:, j]
            
            if j > 0:
                u += torch.matmul(norm_Sigma[j, :j], delta_W_hat[:j, :])
            
            u = quantize_single_weight(u, j, all_args)
            
            if all_args.preserve_zeros:
                u *= all_args.W_nz_mask[:, j]
            
            W_hat[:, j] = u
            delta_W_hat[j, :] -= u
    
    return W_hat


def quantize_module(
    module: torch.nn.Module,
    quant_args: QuantizationArgs,
    hessians_dict: Dict[torch.nn.Module, torch.Tensor],
    nsamples: int,
    blocksize: int = 128,
    percdamp: float = 0.01,
    do_gptq: bool = True,
    num_iter: int = 3,
    calculate_error: bool = True,
) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Quantize a module using GPTQ + QuantEase.
    
    Args:
        module: Linear module to quantize
        quant_args: Quantization configuration
        hessians_dict: Precomputed Hessians
        nsamples: Number of calibration samples
        blocksize: GPTQ block size
        percdamp: Hessian dampening factor
        do_gptq: Use GPTQ initialization
        num_iter: QuantEase refinement iterations
        calculate_error: Compute reconstruction error
        
    Returns:
        Tuple of (error, quantized_weight, scale, zero_point, g_idx)
    """
    strategy = quant_args.strategy
    actorder = quant_args.actorder
    final_shape = module.weight.shape
    final_dtype = module.weight.dtype
    W = module.weight.clone()
    H = hessians_dict[module]
    del hessians_dict[module]
    
    # Create observer for computing quantization parameters
    observer = Observer.load_from_registry(
        quant_args.observer,
        quantization_args=quant_args,
        averaging_constant=1.0,
    )
    
    # Standardize shape
    if isinstance(module, torch.nn.Conv2d):
        W = W.flatten(1)
    elif isinstance(module, transformers.Conv1D):
        W.transpose_(0, 1)
    W = W.to(dtype=GPTQ_PRECISION)
    num_columns = W.shape[1]
    
    # Handle dead columns
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    
    # Add dampening
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(num_columns, device=H.device)
    H[diag, diag] += damp
    
    # Initialize g_idx for group quantization
    g_idx = None
    if strategy == QuantizationStrategy.GROUP:
        g_idx = torch.arange(num_columns, device=W.device, dtype=torch.int) // quant_args.group_size
        
        if actorder == ActivationOrdering.GROUP:
            W, H, perm = _apply_activation_ordering(W, H)
            scale, zero_point = observer(W, g_idx=None)
        elif actorder == ActivationOrdering.WEIGHT:
            scale, zero_point = observer(W, g_idx=None)
            W, H, perm = _apply_activation_ordering(W, H)
            g_idx = g_idx[perm]
        else:
            scale, zero_point = observer(W, g_idx=None)
    else:
        scale, zero_point = observer(W, g_idx=None)
    
    # Sparsity mask
    sparsity = tensor_sparsity(W)
    preserve_zeros = sparsity >= SPARSITY_THRESHOLD
    W_nz_mask = (~torch.isclose(W, torch.zeros(1, device=W.device).float())).float() if preserve_zeros else None
    
    all_args = AllQuantizationArgs(
        strategy=strategy,
        scale=scale,
        zero_point=zero_point,
        quant_args=quant_args,
        g_idx=g_idx,
        preserve_zeros=preserve_zeros,
        W_nz_mask=W_nz_mask,
    )
    
    W_orig = W.clone()
    tick = time.time()
    
    if calculate_error:
        Res0 = torch.diag(torch.matmul(torch.matmul(W_orig, H), W_orig.t()))
        Res0 = torch.sum(Res0).item()
    
    # GPTQ initialization
    if do_gptq:
        W = gptq(H, W, blocksize, all_args)
        logger.info(f"GPTQ time {time.time() - tick:.2f}s")
        
        if calculate_error:
            diff_W = W - W_orig
            Res = torch.diag(torch.matmul(torch.matmul(diff_W, H), diff_W.t()))
            Res = torch.sum(Res).item()
            error = Res / Res0
            logger.info(f"GPTQ error {error:.4f}")
    
    # QuantEase refinement
    W = quantease(W, W_orig, H, num_iter, nsamples, all_args)
    logger.info(f"QuantEase time {time.time() - tick:.2f}s")
    
    if calculate_error:
        diff_W = W - W_orig
        Res = torch.diag(torch.matmul(torch.matmul(diff_W, H), diff_W.t()))
        Res = torch.sum(Res).item()
        error = Res / Res0
        logger.info(f"QuantEase error {error:.4f}")
    else:
        error = -1
    
    # Handle activation ordering
    has_gidx = False
    if strategy == QuantizationStrategy.GROUP:
        if actorder == ActivationOrdering.WEIGHT:
            invperm = torch.argsort(perm)
            W = W[:, invperm]
        elif actorder == ActivationOrdering.GROUP:
            invperm = torch.argsort(perm)
            W = W[:, invperm]
            g_idx = g_idx[invperm]
            has_gidx = True
    
    if not has_gidx:
        g_idx = None
    
    # Restore shape
    if isinstance(module, transformers.Conv1D):
        W.transpose_(0, 1)
    W = W.reshape(final_shape).to(final_dtype)
    
    return (
        error,
        W,
        scale.to(dtype=final_dtype),
        zero_point.to(dtype=quant_args.pytorch_dtype()),
        g_idx,
    )
