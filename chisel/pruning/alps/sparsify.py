"""
ALPS sparsification algorithm.

Implements the ALPS (Improved optimization for highly sparse one-shot pruning) algorithm
from Meng et al., NeurIPS 2024.

Key components:
- L0 projection for enforcing sparsity constraints
- ADMM optimization for solving the sparse regression problem
- Conjugate gradient solver for refinement
"""
import logging
import time
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import transformers

logger = logging.getLogger(__name__)

# Precision for GPTQ-style operations
SGPT_PRECISION = torch.float32


def get_residue(
    B: torch.Tensor,
    B_orig: torch.Tensor, 
    XtX: torch.Tensor,
    YtX: torch.Tensor,
) -> float:
    """Compute the reconstruction residue."""
    Res = torch.matmul(XtX, B) - YtX.T
    Res = torch.diag(torch.matmul((B - B_orig).t(), Res))
    return torch.sum(Res).item()


def L0_proj(
    B: torch.Tensor,
    k_spar: int,
    prunen: int,
    prunem: int,
    preserve_sparsity_mask: bool,
    init_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    L0 projection: Project weights to have at most k_spar nonzeros.
    
    Supports both unstructured and N:M sparsity patterns.
    
    Args:
        B: Weight tensor (transposed)
        k_spar: Number of nonzeros to keep
        prunen: N in N:M sparsity (0 for unstructured)
        prunem: M in N:M sparsity (0 for unstructured)
        preserve_sparsity_mask: Whether to preserve existing zeros
        init_mask: Initial sparsity mask if preserving
        
    Returns:
        Projected weight tensor
    """
    totp, num_cout = B.shape
    
    if prunen == 0:
        # Unstructured sparsity
        if not preserve_sparsity_mask:
            D = B.reshape(-1)
        else:
            D = (B * init_mask).reshape(-1)
        
        # Keep top-k by magnitude
        _, loss_idx = torch.topk(-(D ** 2), totp * num_cout - k_spar)
        D[loss_idx] = 0
        D = D.reshape(totp, num_cout)
    else:
        # N:M structured sparsity
        new_dim = int(totp * num_cout / prunem)
        k_spar = int(totp * num_cout * prunen / prunem)
        
        if not preserve_sparsity_mask:
            D = B.t().reshape((new_dim, prunem))
        else:
            D = (B * init_mask).t().reshape((new_dim, prunem))
        
        # Keep top-N per group of M
        _, loss_idx = torch.topk(-(D ** 2), prunem - prunen, dim=1)
        D = D.scatter(
            src=torch.zeros((new_dim, prunem - prunen), device=B.device),
            dim=1,
            index=loss_idx,
        )
        D = D.reshape(num_cout, totp).t()
    
    return D


def sparsify_weight(
    module: torch.nn.Module,
    hessians_dict: Dict[torch.nn.Module, torch.Tensor],
    sparsity: float,
    prunen: int = 0,
    prunem: int = 0,
    percdamp: float = 0.01,
    rho: float = 0.1,
    max_iter: int = 300,
    update_iter: int = 3,
    switch_iter: int = 30,
    preserve_sparsity_mask: bool = False,
    verbose: bool = False,
) -> Tuple[Optional[float], torch.Tensor]:
    """
    Run ALPS pruning on a layer.
    
    Uses ADMM optimization to find sparse weights that minimize
    reconstruction error on calibration data.
    
    Args:
        module: Linear/Conv module to prune
        hessians_dict: Dictionary of precomputed Hessians
        sparsity: Target sparsity (fraction of zeros)
        prunen: N for N:M sparsity (0 for unstructured)
        prunem: M for N:M sparsity (0 for unstructured)
        percdamp: Dampening factor for Hessian diagonal
        rho: Initial ADMM penalty parameter
        max_iter: Maximum ADMM iterations
        update_iter: Iterations between rho updates
        switch_iter: Iterations before switching convergence criteria
        preserve_sparsity_mask: Preserve existing zeros
        verbose: Print debug info
        
    Returns:
        Tuple of (error, sparsified_weight)
    """
    final_shape = module.weight.shape
    final_dtype = module.weight.dtype
    W = module.weight.clone()
    
    # Get Hessian and remove from dict to free memory
    XtX = hessians_dict[module]
    del hessians_dict[module]
    
    # Handle different layer types
    if isinstance(module, torch.nn.Conv2d):
        W = W.flatten(1)
    elif isinstance(module, transformers.Conv1D):
        W.transpose_(0, 1)
    W = W.to(dtype=SGPT_PRECISION)
    
    # Compute initial sparsity mask if preserving
    init_mask = None
    if preserve_sparsity_mask:
        init_mask = torch.where(
            W == 0,
            torch.tensor(1, dtype=torch.bool),
            torch.tensor(0, dtype=torch.bool),
        ).t()
        current_sparsity = init_mask.sum() / W.numel()
        if current_sparsity > sparsity:
            raise ValueError(
                f"Target sparsity {sparsity} is lower than current sparsity {current_sparsity}. "
                "Set preserve_sparsity_mask=False to allow pruning existing weights."
            )
    
    # Add dampening to Hessian diagonal
    damp1 = percdamp * torch.mean(torch.diag(XtX)).item()
    diag_ind = torch.arange(XtX.shape[0], device=XtX.device)
    XtX[diag_ind, diag_ind] += damp1
    
    # Normalize Hessian
    X_norm = torch.diag(XtX).sqrt() + 1e-8
    XtX = XtX / X_norm
    XtX = (XtX.T / X_norm).T
    
    # Compute normalized target
    YtX = torch.zeros_like(W)
    YtX = torch.matmul(W * X_norm, XtX)
    
    admm_st = time.time()
    
    # Initialize ADMM variables
    XTX_inv = torch.zeros_like(XtX).to(dtype=SGPT_PRECISION)
    B = (W * X_norm).t().clone()
    W = None  # Free memory
    
    if verbose:
        B_orig = B.clone()
    
    V = torch.zeros_like(B)
    D = torch.zeros_like(B)
    D_support_old = torch.zeros_like(B)
    D_support = torch.zeros_like(B)
    
    totp, num_cout = B.shape
    
    # Eigendecomposition for efficient inverse updates
    L, Q = torch.linalg.eigh(XtX.double())
    XTX_inv = (Q @ ((1 / (L + rho)) * Q).T).to(dtype=SGPT_PRECISION)
    
    init_rho = False
    
    if verbose:
        Residue0 = get_residue(torch.zeros_like(B_orig), B_orig, XtX, YtX)
    
    # Compute number of nonzeros to keep
    params = B.shape[0] * B.shape[1]
    k_spar = int(np.round((1 - sparsity) * params))
    
    # Initial projection
    D = L0_proj(B.clone(), k_spar, prunen, prunem, preserve_sparsity_mask, init_mask)
    D_support_old = (D == 0).to(dtype=SGPT_PRECISION).reshape(-1)
    D_init = D.clone()
    
    # ADMM iterations
    for i_admm in range(max_iter):
        # B update (solve linear system)
        B = XTX_inv @ (YtX.T - V + rho * D)
        
        # D update (L0 projection)
        D = (V + rho * B) / rho
        D = L0_proj(D, k_spar, prunen, prunem, preserve_sparsity_mask, init_mask)
        
        # V update (dual variable)
        V = V + rho * (B - D)
        
        # Adaptive rho update
        if (i_admm + 1) % update_iter == 0:
            D_support = (D.reshape(-1) == 0).to(dtype=SGPT_PRECISION)
            supp_change = torch.sum((D_support - D_support_old) ** 2)
            
            if supp_change / k_spar > 0.1:
                init_rho = True
                rho *= 1.3
            elif supp_change / k_spar > 0.005:
                init_rho = True
                rho *= 1.2
            elif supp_change > 0.5:
                if init_rho:
                    rho *= 1.1
                else:
                    rho /= 5
                    B = B_orig.clone() if verbose else (W * X_norm).t().clone()
                    D = D_init.clone()
                    V = torch.zeros_like(B)
            else:
                if init_rho:
                    break
                else:
                    rho /= 5
            
            D_support_old = D_support.clone()
            rho = min(rho, 1e6)
            
            # Update inverse with new rho
            XTX_inv = (Q @ ((1 / (L + rho)) * Q).T).to(dtype=SGPT_PRECISION)
            
            if i_admm >= switch_iter and supp_change / k_spar < 0.0003:
                break
    
    # Final projection
    B = L0_proj(B, k_spar, prunen, prunem, preserve_sparsity_mask, init_mask)
    
    V = None
    D = None
    
    if verbose:
        Residue = get_residue(B, B_orig, XtX, YtX)
        error = Residue / Residue0
        logger.info(f"Before backsolve, error is {error}")
    
    admm_time = time.time() - admm_st
    back_st = time.time()
    
    # Conjugate gradient refinement
    B = cg_batch(
        XtX,
        YtX.T,
        (B != 0).to(dtype=SGPT_PRECISION),
        M_bmm=None,
        X0=B,
        rtol=1e-4,
        atol=0.0,
        maxiter=10,
        verbose=verbose,
    )
    
    back_time = time.time() - back_st
    
    if verbose:
        Residue = get_residue(B, B_orig, XtX, YtX)
        error = Residue / Residue0
        logger.info(f"Number of iter is {i_admm}")
        logger.info(f"Final Error is {error}")
        logger.info(f"Time is admm: {admm_time} back: {back_time}")
    else:
        error = None
    
    # Restore original shape
    if isinstance(module, transformers.Conv1D):
        W = (B / X_norm).reshape(final_shape).to(final_dtype)
    else:
        W = (B.t() / X_norm).reshape(final_shape).to(final_dtype)
    
    return error, W


def cg_batch(
    A: torch.Tensor,
    B: torch.Tensor,
    A_supp: torch.Tensor,
    M_bmm=None,
    X0: Optional[torch.Tensor] = None,
    rtol: float = 1e-3,
    atol: float = 0.0,
    maxiter: Optional[int] = None,
    verbose: bool = False,
) -> torch.Tensor:
    """
    Batch conjugate gradient solver for sparse linear systems.
    
    Solves A @ X = B subject to sparsity pattern A_supp.
    
    Args:
        A: System matrix
        B: Right-hand side
        A_supp: Sparsity support (1 where X can be nonzero)
        M_bmm: Preconditioner (optional)
        X0: Initial guess
        rtol: Relative tolerance
        atol: Absolute tolerance
        maxiter: Maximum iterations
        verbose: Print progress
        
    Returns:
        Solution X
    """
    n, m = B.shape
    
    if M_bmm is None:
        M_bmm = lambda x: x
    if X0 is None:
        X0 = M_bmm(B)
    if maxiter is None:
        maxiter = 5 * n
    
    assert B.shape == (n, m)
    assert X0.shape == (n, m)
    assert rtol > 0 or atol > 0
    
    X_k = X0
    R_k = B - A @ X_k
    R_k = R_k * A_supp
    Z_k = M_bmm(R_k)
    P_k = torch.zeros_like(Z_k)
    
    P_k1 = P_k
    R_k1 = R_k
    R_k2 = R_k
    X_k1 = X0
    Z_k1 = Z_k
    Z_k2 = Z_k
    
    B_norm = torch.norm(B, dim=1)
    stopping_matrix = torch.max(rtol * B_norm, atol * torch.ones_like(B_norm))
    
    if verbose:
        logger.info("%03s | %010s %06s" % ("it", "dist", "it/s"))
    
    optimal = False
    start = time.perf_counter()
    
    for k in range(1, maxiter + 1):
        Z_k = M_bmm(R_k)
        
        if k == 1:
            P_k = Z_k
            R_k1 = R_k
            X_k1 = X_k
            Z_k1 = Z_k
        else:
            R_k2 = R_k1
            Z_k2 = Z_k1
            P_k1 = P_k
            R_k1 = R_k
            Z_k1 = Z_k
            X_k1 = X_k
            denominator = (R_k2 * Z_k2).sum(0)
            denominator[denominator == 0] = 1e-8
            beta = (R_k1 * Z_k1).sum(0) / denominator
            P_k = Z_k1 + beta.unsqueeze(0) * P_k1
        
        denominator = (P_k * (A @ P_k)).sum(0)
        denominator[denominator == 0] = 1e-8
        alpha = (R_k1 * Z_k1).sum(0) / denominator
        X_k = X_k1 + alpha.unsqueeze(0) * P_k
        R_k = R_k1 - alpha.unsqueeze(0) * (A @ P_k)
        R_k = R_k * A_supp
        residual_norm = torch.norm(A @ X_k - B, dim=1)
        
        if verbose:
            logger.info("%03d | %8.4e" % (k, torch.max(residual_norm / B_norm)))
        
        if (residual_norm <= stopping_matrix).all():
            optimal = True
            break
    
    end = time.perf_counter()
    
    if verbose:
        if optimal:
            logger.info(f"Terminated in {k} steps (optimal). Took {(end - start) * 1000:.3f} ms.")
        else:
            logger.info(f"Terminated in {k} steps (reached maxiter). Took {(end - start) * 1000:.3f} ms.")
    
    return X_k
