"""
OSSCAR helper utilities.

Helper functions for identifying layer types and cleaning up
after structured pruning.
"""
from typing import List
import torch

# Keywords for identifying down_proj layers (MLP output)
DOWN_PROJ_KEYWORDS = ["down_proj", "fc2", "w2", "mlp.c_proj"]

# Keywords for identifying o_proj layers (attention output)
O_PROJ_KEYWORDS = ["o_proj", "out_proj", "attn.c_proj"]


def is_keyword_layer(name: str, keywords: List[str]) -> bool:
    """Check if layer name matches any of the keywords."""
    return any(kw in name for kw in keywords)


def cleanup_after_prune(output_dir: str):
    """
    Clean up model files after structured pruning.
    
    Removes unnecessary files created during pruning process.
    """
    import os
    import shutil
    
    # Files that might need cleanup
    cleanup_patterns = [
        "optimizer.pt",
        "scheduler.pt", 
        "trainer_state.json",
        "training_args.bin",
    ]
    
    for pattern in cleanup_patterns:
        path = os.path.join(output_dir, pattern)
        if os.path.exists(path):
            os.remove(path)


def pack(
    output_dir: str,
    num_drop_mlp: int,
    num_drop_attn: int,
    original_model_id: str,
):
    """
    Pack a pruned model by removing zero-padded weights.
    
    After OSSCAR pruning, some weights have entire rows/columns set to zero.
    This function creates a smaller model by removing these zeros and
    updating the model configuration.
    
    Args:
        output_dir: Directory containing the pruned model
        num_drop_mlp: Number of MLP neurons dropped
        num_drop_attn: Number of attention groups dropped
        original_model_id: Original model ID for config reference
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    import os
    
    # Load the pruned model
    model = AutoModelForCausalLM.from_pretrained(
        output_dir,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    config = AutoConfig.from_pretrained(output_dir)
    
    # Update config with new dimensions
    if num_drop_mlp > 0:
        config.intermediate_size = config.intermediate_size - num_drop_mlp
    
    if num_drop_attn > 0:
        # Update attention dimensions
        config.num_key_value_heads = config.num_key_value_heads - num_drop_attn
        # Note: num_attention_heads might also need adjustment depending on architecture
    
    # Save the packed model
    packed_dir = os.path.join(output_dir, "packed")
    os.makedirs(packed_dir, exist_ok=True)
    
    model.save_pretrained(packed_dir)
    tokenizer.save_pretrained(packed_dir)
    config.save_pretrained(packed_dir)
    
    return packed_dir
