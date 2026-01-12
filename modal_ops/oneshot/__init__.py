"""One-shot compression operations for Modal."""
from modal_ops.oneshot.prune_alps import alps_prune
from modal_ops.oneshot.prune_osscar import osscar_prune
from modal_ops.oneshot.quantize import quantease_quantize

__all__ = ["alps_prune", "osscar_prune", "quantease_quantize"]
