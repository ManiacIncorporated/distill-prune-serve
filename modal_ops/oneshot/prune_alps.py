"""
ALPS pruning Modal function.

One-shot unstructured/N:M pruning using ADMM optimization.
Runs on Modal GPU infrastructure.
"""
import logging
import os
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
def alps_prune(
    model_id: str,
    output_name: str,
    sparsity: float = 0.5,
    sparsity_type: Literal["unstructured", "2:4", "4:8"] = "unstructured",
    targets: Optional[List[str]] = None,
    calibration_dataset: str = "HuggingFaceFW/fineweb-edu",
    num_calibration_samples: int = 512,
    calibration_seq_length: int = 2048,
    dampening_frac: float = 0.01,
    rho: float = 0.1,
    max_iter: int = 300,
    tol: float = 1e-4,
    cg_max_iter: int = 15,
    device_map: str = "auto",
    save_format: str = "safetensors",
) -> dict:
    """
    Run ALPS pruning on a model.
    
    Args:
        model_id: HuggingFace model ID or path
        output_name: Name for output directory
        sparsity: Target sparsity level (0.0 to 1.0)
        sparsity_type: Type of sparsity pattern
        targets: List of module patterns to prune (default: Linear layers)
        calibration_dataset: Dataset for calibration
        num_calibration_samples: Number of calibration samples
        calibration_seq_length: Sequence length for calibration
        dampening_frac: Dampening for Hessian diagonal
        rho: ADMM penalty parameter
        max_iter: Maximum ADMM iterations
        tol: Convergence tolerance
        cg_max_iter: Max conjugate gradient iterations
        device_map: Device mapping strategy
        save_format: Model save format
        
    Returns:
        Dict with output path and metrics
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor.modifiers.utils.pytorch_helpers import run_calibration_forward
    from llmcompressor.transformers import oneshot
    
    from chisel.pruning.alps import ALPSModifier
    from chisel.data.calibration import get_calibration_dataloader
    
    logger.info(f"Starting ALPS pruning for {model_id}")
    logger.info(f"Sparsity: {sparsity}, Type: {sparsity_type}")
    
    # Set default targets if not provided
    if targets is None:
        targets = ["re:.*self_attn.*(q_proj|k_proj|v_proj|o_proj)$", "re:.*mlp.*(gate_proj|up_proj|down_proj)$"]
    
    # Configure sparsity structure
    if sparsity_type == "unstructured":
        sparsity_structure = None
    else:
        # Parse N:M pattern
        n, m = map(int, sparsity_type.split(":"))
        sparsity_structure = f"{n}:{m}"
    
    # Create ALPS modifier
    recipe = ALPSModifier(
        sparsity=sparsity,
        sparsity_structure=sparsity_structure,
        targets=targets,
        sequential_update=True,
        dampening_frac=dampening_frac,
        alps_rho=rho,
        alps_max_iter=max_iter,
        alps_tol=tol,
        alps_cg_max_iter=cg_max_iter,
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
    
    # Calculate actual sparsity
    model = AutoModelForCausalLM.from_pretrained(
        str(output_path),
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    
    total_params = 0
    zero_params = 0
    for name, param in model.named_parameters():
        if any(t.replace("re:", "") in name for t in targets):
            total_params += param.numel()
            zero_params += (param == 0).sum().item()
    
    actual_sparsity = zero_params / total_params if total_params > 0 else 0.0
    
    # Commit volume
    compressed_volume.commit()
    
    result = {
        "output_path": str(output_path),
        "model_id": model_id,
        "target_sparsity": sparsity,
        "actual_sparsity": actual_sparsity,
        "sparsity_type": sparsity_type,
        "num_calibration_samples": num_calibration_samples,
    }
    
    logger.info(f"ALPS pruning complete. Actual sparsity: {actual_sparsity:.4f}")
    return result
