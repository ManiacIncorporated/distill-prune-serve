"""
QuantEase quantization Modal function.

GPTQ initialization + coordinate descent refinement for quantization.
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
def quantease_quantize(
    model_id: str,
    output_name: str,
    bits: int = 4,
    group_size: int = 128,
    scheme: Literal["symmetric", "asymmetric"] = "symmetric",
    targets: Optional[List[str]] = None,
    ignore: Optional[List[str]] = None,
    calibration_dataset: str = "HuggingFaceFW/fineweb-edu",
    num_calibration_samples: int = 512,
    calibration_seq_length: int = 2048,
    dampening_frac: float = 0.01,
    gptq_block_size: int = 128,
    quantease_max_iter: int = 100,
    quantease_tol: float = 1e-5,
    device_map: str = "auto",
    save_format: str = "safetensors",
) -> dict:
    """
    Run QuantEase quantization on a model.
    
    QuantEase uses GPTQ for initialization followed by coordinate descent
    for refinement, achieving better quantization accuracy.
    
    Args:
        model_id: HuggingFace model ID or path
        output_name: Name for output directory
        bits: Quantization bit width
        group_size: Group size for quantization (-1 for per-channel)
        scheme: Quantization scheme (symmetric or asymmetric)
        targets: List of module patterns to quantize
        ignore: List of module patterns to skip
        calibration_dataset: Dataset for calibration
        num_calibration_samples: Number of calibration samples
        calibration_seq_length: Sequence length for calibration
        dampening_frac: Dampening for Hessian diagonal
        gptq_block_size: Block size for GPTQ
        quantease_max_iter: Max coordinate descent iterations
        quantease_tol: Convergence tolerance
        device_map: Device mapping strategy
        save_format: Model save format
        
    Returns:
        Dict with output path and metrics
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor.transformers import oneshot
    
    from chisel.quantization.quantease import QuantEaseModifier
    from chisel.data.calibration import get_calibration_dataloader
    
    logger.info(f"Starting QuantEase quantization for {model_id}")
    logger.info(f"Bits: {bits}, Group size: {group_size}, Scheme: {scheme}")
    
    # Set default targets if not provided
    if targets is None:
        targets = ["Linear"]
    
    # Set default ignore patterns if not provided
    if ignore is None:
        ignore = ["lm_head"]
    
    # Create QuantEase modifier
    recipe = QuantEaseModifier(
        bits=bits,
        group_size=group_size,
        scheme=scheme,
        targets=targets,
        ignore=ignore,
        sequential_update=True,
        dampening_frac=dampening_frac,
        block_size=gptq_block_size,
        quantease_max_iter=quantease_max_iter,
        quantease_tol=quantease_tol,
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
    
    # Run one-shot quantization
    oneshot(
        model=model_id,
        dataset=calibration_loader,
        recipe=recipe,
        output_dir=str(output_path),
        save_compressed=True,
        device_map=device_map,
    )
    
    # Get model size metrics
    original_size = sum(
        p.numel() * p.element_size() 
        for p in AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="cpu"
        ).parameters()
    )
    
    quantized_model = AutoModelForCausalLM.from_pretrained(
        str(output_path),
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    
    # Estimate quantized size (bits * params / 8)
    total_params = sum(p.numel() for p in quantized_model.parameters())
    estimated_quantized_size = (total_params * bits) // 8
    
    compression_ratio = original_size / estimated_quantized_size if estimated_quantized_size > 0 else 1.0
    
    # Commit volume
    compressed_volume.commit()
    
    result = {
        "output_path": str(output_path),
        "model_id": model_id,
        "bits": bits,
        "group_size": group_size,
        "scheme": scheme,
        "original_size_bytes": original_size,
        "estimated_quantized_size_bytes": estimated_quantized_size,
        "compression_ratio": compression_ratio,
        "num_calibration_samples": num_calibration_samples,
    }
    
    logger.info(f"QuantEase quantization complete. Compression ratio: {compression_ratio:.2f}x")
    return result
