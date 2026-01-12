"""
Schedule-Free AdamW optimizer.

A modified version of AdamW that doesn't require a learning rate scheduler.
Uses polynomial averaging to adaptively adjust learning rates.

Reference:
    Facebook Research schedule_free repository
"""
import logging
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import torch
import torch.optim

logger = logging.getLogger(__name__)

ParamsT = Union[Iterable[torch.Tensor], Iterable[Dict[str, Any]]]


class AdamWScheduleFree(torch.optim.Optimizer):
    """
    Schedule-Free AdamW optimizer.
    
    As the name suggests, no scheduler is needed with this optimizer.
    Warmup is built in via the warmup_steps parameter.
    
    Important: Call .train() before training and .eval() before evaluation.
    The optimizer should be in eval mode when saving checkpoints.
    
    Args:
        params: Iterable of parameters to optimize
        lr: Learning rate (default: 0.0025)
        betas: Coefficients for computing running averages (default: (0.9, 0.999))
        eps: Term for numerical stability (default: 1e-8)
        weight_decay: L2 penalty (default: 0)
        warmup_steps: Linear warmup steps (default: 0)
        r: Polynomial weighting power (default: 0)
        weight_lr_power: LR power for weight averaging (default: 2.0)
        foreach: Use foreach implementation (default: True if supported)
    """
    
    def __init__(
        self,
        params: ParamsT,
        lr: Union[float, torch.Tensor] = 0.0025,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0,
        warmup_steps: int = 0,
        r: float = 0.0,
        weight_lr_power: float = 2.0,
        foreach: Optional[bool] = None,
    ):
        if foreach is None:
            foreach = hasattr(torch, "_foreach_mul_")
        
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            r=r,
            k=0,
            warmup_steps=warmup_steps,
            train_mode=True,
            weight_sum=0.0,
            lr_max=-1.0,
            weight_lr_power=weight_lr_power,
            weight_decay=weight_decay,
            foreach=foreach,
        )
        super().__init__(params, defaults)
    
    def eval(self):
        """Switch to evaluation mode (interpolate to x)."""
        for group in self.param_groups:
            train_mode = group["train_mode"]
            beta1, _ = group["betas"]
            if train_mode:
                for p in group["params"]:
                    state = self.state[p]
                    if "z" in state:
                        p.data.lerp_(end=state["z"], weight=1 - 1 / beta1)
                group["train_mode"] = False
            else:
                logger.warning("Already in eval mode")
    
    def train(self):
        """Switch to training mode (interpolate to y)."""
        for group in self.param_groups:
            train_mode = group["train_mode"]
            beta1, _ = group["betas"]
            if not train_mode:
                for p in group["params"]:
                    state = self.state[p]
                    if "z" in state:
                        p.data.lerp_(end=state["z"], weight=1 - beta1)
                group["train_mode"] = True
            else:
                logger.warning("Already in train mode")
    
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            eps = group["eps"]
            beta1, beta2 = group["betas"]
            decay = group["weight_decay"]
            k = group["k"]
            r = group["r"]
            warmup_steps = group["warmup_steps"]
            weight_lr_power = group["weight_lr_power"]
            
            # Learning rate schedule (just warmup)
            if k < warmup_steps:
                sched = (k + 1) / warmup_steps
            else:
                sched = 1.0
            
            bias_correction2 = 1 - beta2 ** (k + 1)
            lr = group["lr"] * sched
            
            lr_max = group["lr_max"] = max(lr, group["lr_max"])
            
            # Compute weight for averaging
            weight = ((k + 1) ** r) * (lr_max ** weight_lr_power)
            weight_sum = group["weight_sum"] = group["weight_sum"] + weight
            
            try:
                ckp1 = weight / weight_sum
            except ZeroDivisionError:
                ckp1 = 0
            
            if not group["train_mode"]:
                raise Exception("Not in train mode!")
            
            active_p = [p for p in group["params"] if p.grad is not None]
            
            # Initialize state
            for p in active_p:
                if "z" not in self.state[p]:
                    self.state[p]["z"] = torch.clone(p.data)
                    self.state[p]["exp_avg_sq"] = torch.zeros_like(p.data)
            
            if group["foreach"] and len(active_p) > 0:
                self._foreach_step(active_p, group, lr, beta1, beta2, eps, decay, ckp1, bias_correction2)
            else:
                self._single_step(active_p, group, lr, beta1, beta2, eps, decay, ckp1, bias_correction2)
            
            group["k"] = k + 1
        
        return loss
    
    def _foreach_step(self, active_p, group, lr, beta1, beta2, eps, decay, ckp1, bias_correction2):
        """Vectorized step using foreach operations."""
        y, grad, exp_avg_sq, z = zip(*[
            (p.data, p.grad, self.state[p]["exp_avg_sq"], self.state[p]["z"])
            for p in active_p
        ])
        
        # Update second moment
        torch._foreach_mul_(exp_avg_sq, beta2)
        torch._foreach_addcmul_(exp_avg_sq, grad, grad, value=1 - beta2)
        
        # Compute denominator
        denom = torch._foreach_div(exp_avg_sq, bias_correction2)
        torch._foreach_sqrt_(denom)
        torch._foreach_add_(denom, eps)
        
        # Normalize gradients
        torch._foreach_div_(grad, denom)
        
        # Weight decay
        if decay != 0:
            torch._foreach_add_(grad, y, alpha=decay)
        
        # Update y (parameter) in place
        torch._foreach_lerp_(y, z, weight=ckp1)
        torch._foreach_add_(y, grad, alpha=lr * (beta1 * (1 - ckp1) - 1))
        
        # Update z
        torch._foreach_sub_(z, grad, alpha=lr)
    
    def _single_step(self, active_p, group, lr, beta1, beta2, eps, decay, ckp1, bias_correction2):
        """Single-parameter step."""
        for p in active_p:
            y = p.data
            grad = p.grad.data
            state = self.state[p]
            z = state["z"]
            exp_avg_sq = state["exp_avg_sq"]
            
            # Update second moment
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            denom = exp_avg_sq.sqrt().add_(eps)
            
            # Normalize gradient
            grad_normalized = grad.div_(denom)
            
            # Weight decay
            if decay != 0:
                grad_normalized.add_(y, alpha=decay)
            
            # Update y
            y.lerp_(end=z, weight=ckp1)
            y.add_(grad_normalized, alpha=lr * (beta1 * (1 - ckp1) - 1))
            
            # Update z
            z.sub_(grad_normalized, alpha=lr)
