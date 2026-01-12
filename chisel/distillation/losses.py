"""
Knowledge distillation loss functions.

Implements various per-token distillation losses for training student
models to match teacher distributions.

Supported losses:
- ForwardKL: KL(teacher || student) - mode-covering
- ReverseKL: KL(student || teacher) - mode-seeking
- JSD: Jensen-Shannon Divergence
- CombinedKL: Weighted combination of forward and reverse KL
- TVD: Total Variation Distance
- SkewKL: Skew KL divergence from DistiLLM
"""
import functools
from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn.functional as F
from torch.nn import Module

IGNORE_INDEX = -100

# Check for Liger kernel support
try:
    from liger_kernel.chunked_loss import LigerFusedLinearJSDLoss
    LIGER_AVAILABLE = True
except ImportError:
    LIGER_AVAILABLE = False
    LigerFusedLinearJSDLoss = None


class PerTokenDistillationLoss(ABC, Module):
    """Base class for per-token distillation losses."""
    
    def __init__(self, use_liger: bool = False, *args, **kwargs):
        super().__init__()
        self.use_liger = use_liger and LIGER_AVAILABLE
    
    @abstractmethod
    def per_token_loss(
        self,
        probs: torch.Tensor,
        teacher_probs: torch.Tensor,
        inf_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token loss."""
        pass
    
    def liger_chunked_fused_linear_loss(
        self,
        shift_student_hidden_states: torch.Tensor,
        student_model_lm_head_weight: torch.Tensor,
        shift_teacher_hidden_states: torch.Tensor,
        teacher_model_lm_head_weight: torch.Tensor,
        shift_labels: torch.Tensor,
        ignore_index: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Override in subclasses that support Liger kernel."""
        raise NotImplementedError
    
    @staticmethod
    def _shift_and_mask(
        gt_token_ids: torch.Tensor,
        logits_or_hidden_states: torch.Tensor,
        teacher_logits_hidden_states: torch.Tensor,
        ignore_index: int,
        is_shifted: bool,
    ):
        """Shift logits and create loss mask."""
        shifted_labels = gt_token_ids[:, 1:].contiguous()
        loss_mask = (shifted_labels != ignore_index).int()
        
        if torch.all(1 - loss_mask):
            return torch.tensor(0.0, requires_grad=True)
        
        shifted_student = (
            logits_or_hidden_states if is_shifted 
            else logits_or_hidden_states[:, :-1, :].contiguous()
        )
        shifted_teacher = (
            teacher_logits_hidden_states if is_shifted
            else teacher_logits_hidden_states[:, :-1, :].contiguous()
        )
        
        return shifted_labels, shifted_student, shifted_teacher, loss_mask
    
    def forward(
        self,
        gt_token_ids: torch.Tensor,
        logits_or_hidden_states: torch.Tensor,
        teacher_logits_or_hidden_states: torch.Tensor,
        logits_or_hidden_states_shifted: bool = False,
        ignore_index: int = IGNORE_INDEX,
        temperature: float = 1.0,
        student_model_lm_head_weight: Optional[torch.Tensor] = None,
        teacher_model_lm_head_weight: Optional[torch.Tensor] = None,
        is_eval: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute distillation loss.
        
        Args:
            gt_token_ids: Ground truth token IDs [batch, seq]
            logits_or_hidden_states: Student logits/hidden states [batch, seq, vocab/hidden]
            teacher_logits_or_hidden_states: Teacher logits/hidden states
            logits_or_hidden_states_shifted: Whether inputs are already shifted
            ignore_index: Index to ignore in loss computation
            temperature: Distillation temperature
            student_model_lm_head_weight: LM head weight for Liger mode
            teacher_model_lm_head_weight: Teacher LM head weight for Liger mode
            is_eval: Whether in evaluation mode (disables Liger)
            
        Returns:
            Scalar distillation loss
        """
        if torch.all(gt_token_ids == ignore_index):
            return torch.tensor(0.0, requires_grad=True, device=logits_or_hidden_states.device)
        
        # Use Liger kernel if available and not in eval mode
        if self.use_liger and not is_eval:
            result = self._shift_and_mask(
                gt_token_ids,
                logits_or_hidden_states,
                teacher_logits_or_hidden_states,
                ignore_index,
                logits_or_hidden_states_shifted,
            )
            if isinstance(result, torch.Tensor):
                return result
            
            shift_labels, shift_student, shift_teacher, _ = result
            
            shift_student = shift_student.reshape(-1, shift_student.shape[-1]).contiguous()
            shift_teacher = shift_teacher.reshape(-1, shift_teacher.shape[-1]).contiguous()
            shift_labels = shift_labels.reshape(-1)
            
            return self.liger_chunked_fused_linear_loss(
                shift_student.float(),
                student_model_lm_head_weight.float(),
                shift_teacher.float(),
                teacher_model_lm_head_weight.float(),
                shift_labels,
                ignore_index,
                temperature,
            )
        
        # Standard computation
        logits = logits_or_hidden_states
        teacher_logits = teacher_logits_or_hidden_states
        
        # Pad student logits if vocab size differs
        if teacher_logits.shape[-1] > logits.shape[-1]:
            pad_size = teacher_logits.shape[-1] - logits.shape[-1]
            pad = torch.zeros((*logits.shape[:-1], pad_size), dtype=logits.dtype, device=logits.device)
            logits = torch.cat([logits, pad], dim=-1)
        
        # Apply temperature
        if temperature != 1.0:
            logits = logits / temperature
            teacher_logits = teacher_logits / temperature
        
        result = self._shift_and_mask(
            gt_token_ids, logits, teacher_logits, ignore_index, logits_or_hidden_states_shifted
        )
        if isinstance(result, torch.Tensor):
            return result
        
        shift_labels, shifted_logits, shifted_teacher_logits, loss_mask = result
        inf_mask = torch.isinf(shifted_logits)
        
        teacher_probs = F.softmax(shifted_teacher_logits, dim=-1, dtype=torch.float32)
        probs = F.softmax(shifted_logits, dim=-1, dtype=torch.float32)
        
        per_token_loss = self.per_token_loss(probs, teacher_probs, inf_mask)
        distill_loss = torch.sum(per_token_loss * loss_mask) / torch.sum(loss_mask)
        
        # Temperature scaling (from Hinton 2015)
        return distill_loss * (temperature ** 2)


class ForwardKLDiv(PerTokenDistillationLoss):
    """Forward KL divergence: KL(teacher || student)."""
    
    def liger_chunked_fused_linear_loss(self, *args):
        if not LIGER_AVAILABLE:
            raise RuntimeError("Liger kernel not available")
        liger_fkl = LigerFusedLinearJSDLoss(beta=1.0, weight_hard_loss=0.0, weight_soft_loss=1.0)
        return liger_fkl(*args[:5], student_bias=None, teacher_bias=None)
    
    @staticmethod
    def _per_token_loss(probs, teacher_probs, inf_mask):
        prod_probs = torch.masked_fill(-teacher_probs * torch.log(probs), inf_mask, 0)
        return torch.sum(prod_probs, dim=-1)
    
    def per_token_loss(self, probs, teacher_probs, inf_mask):
        return self._per_token_loss(probs, teacher_probs, inf_mask)


class ReverseKLDiv(PerTokenDistillationLoss):
    """Reverse KL divergence: KL(student || teacher)."""
    
    def liger_chunked_fused_linear_loss(self, *args):
        if not LIGER_AVAILABLE:
            raise RuntimeError("Liger kernel not available")
        liger_rkl = LigerFusedLinearJSDLoss(beta=0.0, weight_hard_loss=0.0, weight_soft_loss=1.0)
        return liger_rkl(*args[:5], student_bias=None, teacher_bias=None)
    
    @staticmethod
    def _per_token_loss(probs, teacher_probs, inf_mask):
        prod_probs = torch.masked_fill(probs * (torch.log(probs) - torch.log(teacher_probs)), inf_mask, 0)
        return torch.sum(prod_probs, dim=-1)
    
    def per_token_loss(self, probs, teacher_probs, inf_mask):
        return self._per_token_loss(probs, teacher_probs, inf_mask)


class CombinedKLDiv(PerTokenDistillationLoss):
    """Combined forward and reverse KL divergence."""
    
    def __init__(self, forward_ratio: float = 0.5, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.forward_ratio = forward_ratio
    
    def per_token_loss(self, probs, teacher_probs, inf_mask):
        forward_kl = ForwardKLDiv._per_token_loss(probs, teacher_probs, inf_mask)
        reverse_kl = ReverseKLDiv._per_token_loss(probs, teacher_probs, inf_mask)
        return torch.lerp(forward_kl, reverse_kl, 1 - self.forward_ratio)


class JSDiv(PerTokenDistillationLoss):
    """Jensen-Shannon Divergence."""
    
    def __init__(self, beta: float = 0.5, use_liger: bool = False, *args, **kwargs):
        super().__init__(use_liger=use_liger)
        self.beta = beta
    
    def liger_chunked_fused_linear_loss(
        self, shift_student, student_weight, shift_teacher, teacher_weight,
        shift_labels, ignore_idx, temperature
    ):
        if not LIGER_AVAILABLE:
            raise RuntimeError("Liger kernel not available")
        fused_jsd = LigerFusedLinearJSDLoss(
            beta=self.beta,
            ignore_index=ignore_idx,
            temperature=temperature,
            weight_hard_loss=0.0,
            weight_soft_loss=1.0,
        )
        return fused_jsd(shift_student, student_weight, shift_teacher, teacher_weight,
                        shift_labels, student_bias=None, teacher_bias=None)
    
    def per_token_loss(self, probs, teacher_probs, inf_mask):
        avg_probs = torch.lerp(probs, teacher_probs, self.beta)
        
        if self.beta == 0.0:
            return ReverseKLDiv._per_token_loss(teacher_probs, avg_probs, inf_mask)
        elif self.beta == 1.0:
            return ReverseKLDiv._per_token_loss(probs, avg_probs, inf_mask)
        else:
            student_kl = ReverseKLDiv._per_token_loss(probs, avg_probs, inf_mask)
            teacher_kl = ReverseKLDiv._per_token_loss(teacher_probs, avg_probs, inf_mask)
            return torch.lerp(student_kl, teacher_kl, self.beta)


class TVDist(PerTokenDistillationLoss):
    """Total Variation Distance."""
    
    def __init__(self, log_scale: bool = False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_scale = log_scale
    
    def per_token_loss(self, probs, teacher_probs, inf_mask):
        if self.log_scale:
            probs, teacher_probs = torch.log(probs), torch.log(teacher_probs)
        abs_diff = torch.masked_fill(torch.abs(probs - teacher_probs), inf_mask, 0)
        return 0.5 * torch.sum(abs_diff, dim=-1)


class SkewKLDiv(PerTokenDistillationLoss):
    """Skew KL divergence from DistiLLM paper."""
    
    def __init__(self, alpha: float = 0.1, reverse: bool = False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.reverse = reverse
    
    def per_token_loss(self, probs, teacher_probs, inf_mask):
        if self.reverse:
            teacher_probs, probs = probs, teacher_probs
        avg_probs = torch.lerp(probs, teacher_probs, self.alpha)
        return ReverseKLDiv._per_token_loss(teacher_probs, avg_probs, inf_mask)


# Loss function registry
DISTILL_LOSS_MAP = {
    "forward_kl": ForwardKLDiv,
    "reverse_kl": ReverseKLDiv,
    "combined_kl": CombinedKLDiv,
    "js": JSDiv,
    "tvd": TVDist,
    "skl": SkewKLDiv,
    "srkl": functools.partial(SkewKLDiv, reverse=True),
    "fljsd": functools.partial(JSDiv, use_liger=True),
    "default": ForwardKLDiv,
}


def get_distill_loss(
    loss_type: str,
    use_liger: bool = False,
    **kwargs,
) -> PerTokenDistillationLoss:
    """
    Get a distillation loss function by name.
    
    Args:
        loss_type: Name of loss function
        use_liger: Enable Liger kernel acceleration
        **kwargs: Additional arguments for specific loss types
        
    Returns:
        Instantiated loss function
    """
    if loss_type not in DISTILL_LOSS_MAP:
        raise ValueError(f"Unknown loss type: {loss_type}. Available: {list(DISTILL_LOSS_MAP.keys())}")
    
    loss_cls = DISTILL_LOSS_MAP[loss_type]
    
    # Handle partial functions
    if isinstance(loss_cls, functools.partial):
        return loss_cls(use_liger=use_liger, **kwargs)
    
    return loss_cls(use_liger=use_liger, **kwargs)
