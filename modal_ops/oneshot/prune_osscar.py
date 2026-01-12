"""
OSSCAR pruning Modal function.

Structured pruning that removes entire MLP neurons or attention groups.
Runs on Modal GPU infrastructure.
"""
import logging
from pathlib import Path
from typing import Optional, List, Literal

import modal

from modal_app import app, oneshot_image, compressed_volume

logger = logging.getLogger(__name__)


@app.function(
    image=oneshot_image,
    gpu=modal.gpu.H100(count=1),
    volumes={"/output": compressed_volume},
    timeout=60 * 60 * 4,  # 4 hours
    memory=32768,
)
def osscar_prune(
    model_id: str,
    output_name: str,
    sparsity: float = 0.25,
    prune_type: Literal["mlp", "attention", "both"] = "mlp",
    targets: Optional[List[str]] = None,
    calibration_dataset: str = "HuggingFaceFW/fineweb-edu",
    num_calibration_samples: int = 512,
    calibration_seq_length: int = 2048,
    dampening_frac: float = 0.01,
    rho: float = 0.1,
    max_iter: int = 100,
    device_map: str = "auto",
    save_format: str = "safetensors",
) -> dict:
    """
    Run OSSCAR structured pruning on a model.
    
    OSSCAR prunes entire MLP neurons or attention head groups while
    maintaining gradient-based structure.
    
    Args:
        model_id: HuggingFace model ID or path
        output_name: Name for output directory
        sparsity: Target sparsity level (0.0 to 1.0)
        prune_type: What to prune (mlp neurons, attention groups, or both)
        targets: List of module patterns to prune
        calibration_dataset: Dataset for calibration
        num_calibration_samples: Number of calibration samples
        calibration_seq_length: Sequence length for calibration
        dampening_frac: Dampening for Hessian diagonal
        rho: ADMM penalty parameter
        max_iter: Maximum iterations
        device_map: Device mapping strategy
        save_format: Model save format
        
    Returns:
        Dict with output path and metrics
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor.transformers import oneshot
    
    from chisel.pruning.osscar import OSSCARModifier
    from chisel.data.calibration import get_calibration_dataloader
    
    logger.info(f"Starting OSSCAR structured pruning for {model_id}")
    logger.info(f"Sparsity: {sparsity}, Type: {prune_type}")
    
    # Set default targets based on prune_type
    if targets is None:
        if prune_type == "mlp":
            targets = ["re:.*mlp.*(gate_proj|up_proj|down_proj)$"]
        elif prune_type == "attention":
            targets = ["re:.*self_attn.*(q_proj|k_proj|v_proj|o_proj)$"]
        else:  # both
            targets = [
                "re:.*self_attn.*(q_proj|k_proj|v_proj|o_proj)$",
                "re:.*mlp.*(gate_proj|up_proj|down_proj)$",
            ]
    
    # Create OSSCAR modifier
    recipe = OSSCARModifier(
        sparsity=sparsity,
        targets=targets,
        sequential_update=True,
        dampening_frac=dampening_frac,
        osscar_rho=rho,
        osscar_max_iter=max_iter,
        prune_type=prune_type,
    )
    
    # Load tokenizer for calibration
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create calibration dataloader
    calibration_loader = get_calibration_dataloader(
        dataset_name=calibration_dataset,
        tokenizer=tokenizer,
        num_samples=num_calibration_samples,
        seq_length=calibration_seq_length,
        batch_size=1,
    )
    
    output_path = Path("/output") / output_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Run one-shot pruning
    oneshot(
        model=model_id,
        dataset=calibration_loader,
        recipe=recipe,
        output_dir=str(output_path),
        save_compressed=True,
        device_map=device_map,
    )
    
    # Get model info for metrics
    model = AutoModelForCausalLM.from_pretrained(
        str(output_path),
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    
    # Count pruned dimensions
    pruned_neurons = 0
    total_neurons = 0
    for name, param in model.named_parameters():
        if "mlp" in name and "weight" in name:
            if param.dim() == 2:
                # Check for zeroed rows/columns
                row_norms = param.abs().sum(dim=1)
                col_norms = param.abs().sum(dim=0)
                pruned_neurons += (row_norms == 0).sum().item()
                pruned_neurons += (col_norms == 0).sum().item()
                total_neurons += len(row_norms) + len(col_norms)
    
    neuron_sparsity = pruned_neurons / total_neurons if total_neurons > 0 else 0.0
    
    # Commit volume
    compressed_volume.commit()
    
    result = {
        "output_path": str(output_path),
        "model_id": model_id,
        "target_sparsity": sparsity,
        "neuron_sparsity": neuron_sparsity,
        "prune_type": prune_type,
        "num_calibration_samples": num_calibration_samples,
    }
    
    logger.info(f"OSSCAR pruning complete. Neuron sparsity: {neuron_sparsity:.4f}")
    return result
