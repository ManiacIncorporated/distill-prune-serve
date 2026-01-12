"""
Maniac Compress - Modal-native LLM compression library.

A re-implementation of fmchisel for Modal serverless GPU compute.
Supports: ALPS pruning, OSSCAR structured pruning, QuantEase quantization,
and knowledge distillation (supervised, on-policy, sequence-level).
"""
import modal

app = modal.App("maniac-compress")

# =============================================================================
# Images
# =============================================================================

# Base image for one-shot compression (pruning, quantization)
oneshot_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.6.0,<2.8.0",
        "transformers>=4.48.0,<5.0.0",
        "datasets>=4.0.0,<5.0.0",
        "accelerate>=0.30.0",
        "llmcompressor==0.5.1",
        "compressed-tensors",
        "loguru",
        "pydantic>=2.0.0",
    )
    .add_local_python_source("chisel")
    .add_local_python_source("modal_ops")
)

# Extended image for distillation (needs Lightning, Liger, PEFT, etc.)
distill_image = oneshot_image.pip_install(
    "lightning>=2.3.2,<3.0.0",
    "liger-kernel>=0.5.0,<1.0.0",
    "peft>=0.13.0",
    "trl>=0.12.0",
    "bitsandbytes",
)

# =============================================================================
# Volumes
# =============================================================================

compressed_volume = modal.Volume.from_name("maniac-compressed", create_if_missing=True)
base_models_volume = modal.Volume.from_name("maniac-base-models", create_if_missing=True)

# =============================================================================
# Exports
# =============================================================================

__all__ = [
    "app",
    "oneshot_image",
    "distill_image",
    "compressed_volume",
    "base_models_volume",
]

# =============================================================================
# CLI Entry Point
# =============================================================================

@app.local_entrypoint()
def main(
    # Required
    model: str,
    output: str,
    # Method selection
    method: str = "alps",
    # Pruning args
    sparsity: float = 0.5,
    mask_structure: str = "2:4",
    num_drop_mlp: int = 128,
    num_drop_attn: int = 0,
    # Quantization args
    num_bits: int = 4,
    group_size: int = 128,
    # Distillation args
    teacher: str = None,
    loss_type: str = "forward_kl",
    num_epochs: int = 3,
    distill_method: str = "on_policy",
    # Pipeline args
    pipeline_stages: str = "prune,quantize",
    # Common
    num_samples: int = 1024,
    max_seq_length: int = 2048,
):
    """
    Maniac Compression CLI - Modal-native implementation of fmchisel.
    
    Methods:
        alps          - ALPS unstructured/N:M pruning
        osscar        - OSSCAR structured pruning (drop MLP neurons/attention groups)
        quantize      - QuantEase weight quantization
        distill       - Knowledge distillation (use --distill-method to specify type)
        pipeline      - Multi-stage pipeline (use --pipeline-stages)
    
    Examples:
        # ALPS 2:4 pruning
        modal run modal_app.py --model Qwen/Qwen2.5-7B-Instruct --output qwen7b_24 --method alps
        
        # ALPS 50% unstructured pruning
        modal run modal_app.py --model Qwen/Qwen2.5-7B-Instruct --output qwen7b_50 \\
            --method alps --mask-structure 0:0 --sparsity 0.5
        
        # OSSCAR structured pruning
        modal run modal_app.py --model Qwen/Qwen2.5-7B-Instruct --output qwen7b_osscar \\
            --method osscar --num-drop-mlp 256 --num-drop-attn 2
        
        # QuantEase W4 quantization
        modal run modal_app.py --model Qwen/Qwen2.5-7B-Instruct --output qwen7b_w4 --method quantize
        
        # On-policy distillation
        modal run modal_app.py --model Qwen/Qwen2.5-7B-Instruct --output qwen7b_kd \\
            --method distill --teacher meta-llama/Llama-3.1-70B-Instruct
        
        # Full pipeline: Prune + Quantize
        modal run modal_app.py --model Qwen/Qwen2.5-7B-Instruct --output qwen7b_compressed \\
            --method pipeline --pipeline-stages prune,quantize
    """
    print(f"=" * 60)
    print(f"Maniac Compress")
    print(f"=" * 60)
    print(f"Method: {method}")
    print(f"Model: {model}")
    print(f"Output: {output}")
    print(f"=" * 60)
    
    if method == "alps":
        from modal_ops.oneshot.prune_alps import alps_prune
        result = alps_prune.remote(
            model_id=model,
            output_name=output,
            sparsity=sparsity,
            mask_structure=mask_structure,
            num_samples=num_samples,
            max_seq_length=max_seq_length,
        )
    
    elif method == "osscar":
        from modal_ops.oneshot.prune_osscar import osscar_prune
        result = osscar_prune.remote(
            model_id=model,
            output_name=output,
            num_drop_mlp_neuron=num_drop_mlp,
            num_drop_attn_group=num_drop_attn,
            num_samples=num_samples,
            max_seq_length=max_seq_length,
        )
    
    elif method == "quantize":
        from modal_ops.oneshot.quantize import quantease_quantize
        result = quantease_quantize.remote(
            model_id=model,
            output_name=output,
            num_bits=num_bits,
            group_size=group_size,
            num_samples=num_samples,
            max_seq_length=max_seq_length,
        )
    
    elif method == "distill":
        if not teacher:
            raise ValueError("--teacher required for distillation")
        
        if distill_method == "on_policy":
            from modal_ops.distill.on_policy import on_policy_distill
            result = on_policy_distill.remote(
                student_model=model,
                teacher_model=teacher,
                output_name=output,
                loss_type=loss_type,
                num_epochs=num_epochs,
            )
        elif distill_method == "sequence_level":
            from modal_ops.distill.sequence_level import sequence_level_distill
            result = sequence_level_distill.remote(
                student_model=model,
                teacher_model=teacher,
                output_name=output,
                loss_type=loss_type,
                num_epochs=num_epochs,
            )
        else:  # supervised
            from modal_ops.distill.supervised import supervised_distill
            result = supervised_distill.remote(
                student_model=model,
                teacher_model=teacher,
                output_name=output,
                loss_type=loss_type,
                num_epochs=num_epochs,
            )
    
    elif method == "pipeline":
        from workflows.full_compression import full_compression_pipeline
        stages = pipeline_stages.split(",")
        result = full_compression_pipeline.remote(
            model_id=model,
            output_name=output,
            teacher_model=teacher if "distill" in stages else None,
            distill_method=distill_method if "distill" in stages else None,
            prune_method="alps" if "prune" in stages else None,
            sparsity=sparsity,
            mask_structure=mask_structure,
            quantize="quantize" in stages,
            num_bits=num_bits,
            num_samples=num_samples,
        )
    
    else:
        raise ValueError(f"Unknown method: {method}. Use: alps, osscar, quantize, distill, pipeline")
    
    print(f"\nResult: {result}")
    return result
