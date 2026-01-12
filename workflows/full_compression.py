"""
Full compression pipeline workflow.

Orchestrates the complete model compression process following the paper's methodology:

Pipeline Stages:
1. Foundation Model (FM) Setup - Start with teacher model
2. Knowledge Distillation (KD) - Train smaller student from FM teacher
3. Structured Pruning - Remove neurons/attention heads from distilled student
4. Re-distillation - Recover performance lost from pruning
5. Quantization (Optional) - Reduce weight precision for inference

This ordering ensures:
- KD creates a capable smaller student BEFORE destructive compression
- Pruning operates on an already-distilled model
- Re-distillation recovers quality after pruning
- Quantization is applied last as a serving optimization

Each stage can be enabled/disabled independently.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Literal, Dict, Any

import modal

from modal_app import app, compressed_volume

logger = logging.getLogger(__name__)


@dataclass
class CompressionPipelineConfig:
    """Configuration for the full compression pipeline."""

    # Model settings
    teacher_model_id: str  # The foundation model (FM) to compress
    student_model_id: Optional[str] = None  # Optional: pre-existing student, otherwise distill from teacher
    output_name: str = "compressed_model"

    # Stage 1: Initial Knowledge Distillation (FM -> Student)
    enable_initial_distillation: bool = True
    initial_distill_method: Literal["supervised", "on-policy", "sequence-level"] = "supervised"
    initial_distill_loss: str = "forward_kl"
    initial_distill_temperature: float = 1.0
    initial_distillation_loss_ratio: float = 0.9  # 90% KL div, 10% CE
    initial_num_distill_samples: int = 50000
    initial_num_distill_epochs: int = 1

    # Stage 2: Structured Pruning (on distilled student)
    enable_structured_pruning: bool = True
    structured_sparsity: float = 0.25
    prune_type: Literal["mlp", "attention", "both"] = "mlp"
    num_drop_mlp_neurons: Optional[int] = None  # If None, computed from sparsity
    num_drop_attn_groups: Optional[int] = None

    # Stage 2b: Optional Unstructured Pruning (can combine with structured)
    enable_unstructured_pruning: bool = False
    unstructured_sparsity: float = 0.5
    sparsity_type: Literal["unstructured", "2:4", "4:8"] = "2:4"

    # Stage 3: Re-distillation (recover after pruning)
    enable_redistillation: bool = True
    redistill_method: Literal["supervised", "on-policy", "sequence-level"] = "on-policy"
    redistill_loss: str = "forward_kl"
    redistill_temperature: float = 1.0
    redistillation_loss_ratio: float = 0.9
    redistill_num_samples: int = 50000
    redistill_num_epochs: int = 1

    # Stage 4: Quantization (optional, for serving)
    enable_quantization: bool = False
    quant_bits: int = 4
    quant_group_size: int = 128
    quant_scheme: Literal["symmetric", "asymmetric"] = "symmetric"

    # Calibration settings (shared across stages)
    calibration_dataset: str = "HuggingFaceFW/fineweb-edu"
    num_calibration_samples: int = 512
    calibration_seq_length: int = 2048

    # Training settings (shared)
    learning_rate: float = 2e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    use_liger: bool = True
    use_schedule_free: bool = True


@app.function(
    gpu=modal.gpu.H100(count=1),
    volumes={"/output": compressed_volume},
    timeout=60 * 60 * 48,  # 48 hours for full pipeline
    memory=65536,
)
def full_compression_pipeline(
    config: CompressionPipelineConfig,
) -> Dict[str, Any]:
    """
    Run the full model compression pipeline following paper methodology.

    Pipeline Stages (in order):
    1. Knowledge Distillation - Train student from FM teacher
    2. Structured Pruning - Remove neurons/heads from distilled student
       2b. Optional: Unstructured pruning (ALPS) for additional sparsity
    3. Re-distillation - Recover performance after pruning
    4. Quantization (Optional) - Reduce precision for serving

    This ordering ensures KD creates a capable student BEFORE pruning,
    then re-distillation recovers quality lost from compression.

    Args:
        config: Pipeline configuration

    Returns:
        Dict with final output path and per-stage metrics
    """
    from modal_ops.oneshot import alps_prune, osscar_prune, quantease_quantize
    from modal_ops.distill import supervised_distill, on_policy_distill, sequence_level_distill

    results = {
        "config": config.__dict__,
        "stages": {},
    }

    teacher_model = config.teacher_model_id
    current_model = config.student_model_id or config.teacher_model_id
    output_base = Path("/output") / config.output_name
    output_base.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # STAGE 1: Initial Knowledge Distillation (FM Teacher -> Student)
    # =========================================================================
    # This creates a smaller, capable student model from the foundation model.
    # The student learns from teacher soft targets before any destructive compression.
    if config.enable_initial_distillation:
        logger.info("=== Stage 1: Initial Knowledge Distillation (FM -> Student) ===")
        logger.info(f"Teacher: {teacher_model}")
        logger.info(f"Method: {config.initial_distill_method}, Loss: {config.initial_distill_loss}")

        distill_kwargs = dict(
            student_model_id=current_model,
            teacher_model_id=teacher_model,
            output_name=f"{config.output_name}/stage1_initial_distill",
            dataset_name=config.calibration_dataset,
            num_train_samples=config.initial_num_distill_samples,
            num_epochs=config.initial_num_distill_epochs,
            learning_rate=config.learning_rate,
            batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            distill_loss=config.initial_distill_loss,
            temperature=config.initial_distill_temperature,
            distillation_loss_ratio=config.initial_distillation_loss_ratio,
            use_liger=config.use_liger,
            use_schedule_free=config.use_schedule_free,
        )

        if config.initial_distill_method == "supervised":
            distill_result = supervised_distill.remote(**distill_kwargs)
        elif config.initial_distill_method == "on-policy":
            distill_result = on_policy_distill.remote(**distill_kwargs)
        elif config.initial_distill_method == "sequence-level":
            distill_result = sequence_level_distill.remote(**distill_kwargs)
        else:
            raise ValueError(f"Unknown distillation method: {config.initial_distill_method}")

        results["stages"]["initial_distillation"] = distill_result
        current_model = distill_result["output_path"]
        logger.info(f"Initial distillation complete. Loss: {distill_result['final_val_loss']:.4f}")

    # =========================================================================
    # STAGE 2: Structured Pruning (OSSCAR)
    # =========================================================================
    # Remove entire neurons/attention heads from the distilled student.
    # This reduces model size while maintaining structure.
    if config.enable_structured_pruning:
        logger.info("=== Stage 2: Structured Pruning (OSSCAR) ===")
        logger.info(f"Target sparsity: {config.structured_sparsity:.0%}, Type: {config.prune_type}")

        osscar_result = osscar_prune.remote(
            model_id=current_model,
            output_name=f"{config.output_name}/stage2_structured_prune",
            sparsity=config.structured_sparsity,
            prune_type=config.prune_type,
            num_drop_mlp_neurons=config.num_drop_mlp_neurons,
            num_drop_attn_groups=config.num_drop_attn_groups,
            calibration_dataset=config.calibration_dataset,
            num_calibration_samples=config.num_calibration_samples,
            calibration_seq_length=config.calibration_seq_length,
        )

        results["stages"]["structured_pruning"] = osscar_result
        current_model = osscar_result["output_path"]
        logger.info(f"Structured pruning complete. Neuron sparsity: {osscar_result['neuron_sparsity']:.4f}")

    # =========================================================================
    # STAGE 2b: Optional Unstructured Pruning (ALPS)
    # =========================================================================
    # Additional weight-level sparsity (e.g., 2:4 pattern for tensor cores).
    # Applied after structured pruning for combined compression.
    if config.enable_unstructured_pruning:
        logger.info("=== Stage 2b: Unstructured Pruning (ALPS) ===")
        logger.info(f"Target sparsity: {config.unstructured_sparsity:.0%}, Pattern: {config.sparsity_type}")

        alps_result = alps_prune.remote(
            model_id=current_model,
            output_name=f"{config.output_name}/stage2b_unstructured_prune",
            sparsity=config.unstructured_sparsity,
            sparsity_type=config.sparsity_type,
            calibration_dataset=config.calibration_dataset,
            num_calibration_samples=config.num_calibration_samples,
            calibration_seq_length=config.calibration_seq_length,
        )

        results["stages"]["unstructured_pruning"] = alps_result
        current_model = alps_result["output_path"]
        logger.info(f"Unstructured pruning complete. Sparsity: {alps_result['actual_sparsity']:.4f}")

    # =========================================================================
    # STAGE 3: Re-distillation (Recovery after Pruning)
    # =========================================================================
    # Re-distill the pruned model to recover performance lost during compression.
    # Uses the original FM teacher to reinforce knowledge in the compact model.
    if config.enable_redistillation:
        logger.info("=== Stage 3: Re-distillation (Post-Pruning Recovery) ===")
        logger.info(f"Teacher: {teacher_model}")
        logger.info(f"Method: {config.redistill_method}, Loss: {config.redistill_loss}")

        redistill_kwargs = dict(
            student_model_id=current_model,
            teacher_model_id=teacher_model,  # Use original FM as teacher
            output_name=f"{config.output_name}/stage3_redistill",
            dataset_name=config.calibration_dataset,
            num_train_samples=config.redistill_num_samples,
            num_epochs=config.redistill_num_epochs,
            learning_rate=config.learning_rate,
            batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            distill_loss=config.redistill_loss,
            temperature=config.redistill_temperature,
            distillation_loss_ratio=config.redistillation_loss_ratio,
            use_liger=config.use_liger,
            use_schedule_free=config.use_schedule_free,
        )

        if config.redistill_method == "supervised":
            redistill_result = supervised_distill.remote(**redistill_kwargs)
        elif config.redistill_method == "on-policy":
            redistill_result = on_policy_distill.remote(**redistill_kwargs)
        elif config.redistill_method == "sequence-level":
            redistill_result = sequence_level_distill.remote(**redistill_kwargs)
        else:
            raise ValueError(f"Unknown redistillation method: {config.redistill_method}")

        results["stages"]["redistillation"] = redistill_result
        current_model = redistill_result["output_path"]
        logger.info(f"Re-distillation complete. Final loss: {redistill_result['final_val_loss']:.4f}")

    # =========================================================================
    # STAGE 4: Quantization (Optional - for Serving)
    # =========================================================================
    # Post-training quantization to reduce memory footprint and improve inference.
    # Applied last as a serving optimization.
    if config.enable_quantization:
        logger.info("=== Stage 4: Quantization (QuantEase) ===")
        logger.info(f"Bits: {config.quant_bits}, Group size: {config.quant_group_size}")

        quant_result = quantease_quantize.remote(
            model_id=current_model,
            output_name=f"{config.output_name}/stage4_quantize",
            bits=config.quant_bits,
            group_size=config.quant_group_size,
            scheme=config.quant_scheme,
            calibration_dataset=config.calibration_dataset,
            num_calibration_samples=config.num_calibration_samples,
            calibration_seq_length=config.calibration_seq_length,
        )

        results["stages"]["quantization"] = quant_result
        current_model = quant_result["output_path"]
        logger.info(f"Quantization complete. Compression: {quant_result['compression_ratio']:.2f}x")

    # =========================================================================
    # Final Results
    # =========================================================================
    results["final_model_path"] = current_model
    results["success"] = True

    # Commit volume
    compressed_volume.commit()

    logger.info("=== Pipeline Complete ===")
    logger.info(f"Final model: {current_model}")
    logger.info("Stages completed:")
    for stage_name in results["stages"]:
        logger.info(f"  - {stage_name}")

    return results


@app.local_entrypoint()
def run_pipeline(
    # Model settings
    teacher: str,
    output: str,
    student: Optional[str] = None,
    # Stage 1: Initial Distillation
    no_initial_distill: bool = False,
    initial_distill_method: str = "supervised",
    initial_distill_loss: str = "forward_kl",
    initial_distill_samples: int = 50000,
    initial_distill_epochs: int = 1,
    # Stage 2: Structured Pruning
    structured_sparsity: float = 0.25,
    prune_type: str = "mlp",
    no_structured_pruning: bool = False,
    # Stage 2b: Unstructured Pruning (optional)
    unstructured_sparsity: float = 0.0,
    sparsity_type: str = "2:4",
    # Stage 3: Re-distillation
    no_redistill: bool = False,
    redistill_method: str = "on-policy",
    redistill_loss: str = "forward_kl",
    redistill_samples: int = 50000,
    redistill_epochs: int = 1,
    # Stage 4: Quantization (optional)
    quant_bits: int = 0,  # 0 = disabled
    quant_group_size: int = 128,
    # Training settings
    temperature: float = 1.0,
    learning_rate: float = 2e-5,
    batch_size: int = 4,
):
    """
    CLI entrypoint for the full compression pipeline.

    Pipeline follows the paper methodology:
    1. Knowledge Distillation (FM -> Student)
    2. Structured Pruning (OSSCAR)
    3. Re-distillation (recover after pruning)
    4. Quantization (optional, for serving)

    Example:
        modal run workflows/full_compression.py \\
            --teacher meta-llama/Llama-3.1-70B \\
            --student meta-llama/Llama-3.1-8B \\
            --output llama-3.1-8b-compressed \\
            --structured-sparsity 0.25 \\
            --redistill-method on-policy

    Full pipeline with quantization:
        modal run workflows/full_compression.py \\
            --teacher Qwen/Qwen2.5-72B \\
            --student Qwen/Qwen2.5-7B \\
            --output qwen7b-compressed \\
            --structured-sparsity 0.2 \\
            --quant-bits 4
    """
    config = CompressionPipelineConfig(
        # Model settings
        teacher_model_id=teacher,
        student_model_id=student,
        output_name=output,
        # Stage 1: Initial Distillation
        enable_initial_distillation=not no_initial_distill,
        initial_distill_method=initial_distill_method,
        initial_distill_loss=initial_distill_loss,
        initial_distill_temperature=temperature,
        initial_num_distill_samples=initial_distill_samples,
        initial_num_distill_epochs=initial_distill_epochs,
        # Stage 2: Structured Pruning
        enable_structured_pruning=not no_structured_pruning and structured_sparsity > 0,
        structured_sparsity=structured_sparsity,
        prune_type=prune_type,
        # Stage 2b: Unstructured Pruning
        enable_unstructured_pruning=unstructured_sparsity > 0,
        unstructured_sparsity=unstructured_sparsity,
        sparsity_type=sparsity_type,
        # Stage 3: Re-distillation
        enable_redistillation=not no_redistill,
        redistill_method=redistill_method,
        redistill_loss=redistill_loss,
        redistill_temperature=temperature,
        redistill_num_samples=redistill_samples,
        redistill_num_epochs=redistill_epochs,
        # Stage 4: Quantization
        enable_quantization=quant_bits > 0,
        quant_bits=quant_bits if quant_bits > 0 else 4,
        quant_group_size=quant_group_size,
        # Training
        learning_rate=learning_rate,
        batch_size=batch_size,
    )

    print("=" * 60)
    print("LLM COMPRESSION PIPELINE")
    print("=" * 60)
    print(f"\nTeacher Model: {teacher}")
    print(f"Student Model: {student or '(same as teacher)'}")
    print(f"Output: {output}")
    print("\nPipeline Stages:")
    print("-" * 40)

    stage_num = 1
    if config.enable_initial_distillation:
        print(f"  {stage_num}. Initial Distillation")
        print(f"       Method: {config.initial_distill_method}")
        print(f"       Loss: {config.initial_distill_loss}")
        print(f"       Samples: {config.initial_num_distill_samples:,}")
        stage_num += 1

    if config.enable_structured_pruning:
        print(f"  {stage_num}. Structured Pruning (OSSCAR)")
        print(f"       Sparsity: {config.structured_sparsity:.0%}")
        print(f"       Type: {config.prune_type}")
        stage_num += 1

    if config.enable_unstructured_pruning:
        print(f"  {stage_num}. Unstructured Pruning (ALPS)")
        print(f"       Sparsity: {config.unstructured_sparsity:.0%}")
        print(f"       Pattern: {config.sparsity_type}")
        stage_num += 1

    if config.enable_redistillation:
        print(f"  {stage_num}. Re-distillation (Recovery)")
        print(f"       Method: {config.redistill_method}")
        print(f"       Loss: {config.redistill_loss}")
        print(f"       Samples: {config.redistill_num_samples:,}")
        stage_num += 1

    if config.enable_quantization:
        print(f"  {stage_num}. Quantization (QuantEase)")
        print(f"       Bits: {config.quant_bits}")
        print(f"       Group size: {config.quant_group_size}")

    print("-" * 40)
    print("\nStarting pipeline...")

    result = full_compression_pipeline.remote(config)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nFinal model: {result['final_model_path']}")

    print("\nStage Results:")
    for stage, metrics in result.get("stages", {}).items():
        print(f"\n  {stage}:")
        for k, v in metrics.items():
            if k == "output_path":
                continue
            if isinstance(v, float):
                print(f"    {k}: {v:.4f}")
            else:
                print(f"    {k}: {v}")

    return result
