"""
Configuration dataclasses for Maniac Compress.

Mirrors fmchisel's configuration system with:
- CalibrationDataConfig: Calibration data settings
- PruningConfig: ALPS/OSSCAR pruning settings
- QuantizationConfig: QuantEase quantization settings
- DistillConfig: Knowledge distillation settings
- CompressionPipelineConfig: Full pipeline configuration
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union


@dataclass
class CalibrationDataConfig:
    """Configuration for calibration data used in one-shot compression."""
    
    dataset: str = "allenai/c4"
    data_split: str = "train"
    data_field: str = "text"
    data_dir: Optional[str] = "en"
    num_samples: int = 1024
    max_seq_length: int = 2048
    
    # Tokenization settings
    padding: bool = False
    truncation: bool = True
    add_special_tokens: bool = False


@dataclass
class PruningConfig:
    """Configuration for pruning (ALPS, OSSCAR, SparseGPT, Wanda)."""
    
    method: Literal["alps", "osscar", "sparsegpt", "wanda"] = "alps"
    
    # Sparsity settings (for ALPS, SparseGPT, Wanda)
    sparsity: float = 0.5
    mask_structure: str = "2:4"  # "0:0" for unstructured, "N:M" for N:M sparsity
    
    # Algorithm settings
    dampening_frac: float = 0.01
    preserve_sparsity_mask: bool = False
    
    # ALPS-specific
    alps_max_iter: int = 300
    alps_update_iter: int = 3
    alps_switch_iter: int = 30
    alps_rho: float = 0.1
    
    # OSSCAR-specific (structured pruning)
    num_drop_mlp_neuron: int = 0
    num_drop_attn_group: int = 0
    osscar_update_iter_mlp: int = 1
    osscar_update_iter_attn: int = 1
    
    # Output settings
    save_compressed: bool = False
    
    # Targets
    targets: Union[str, List[str]] = "__ALL_PRUNABLE__"
    ignore: List[str] = field(default_factory=list)


@dataclass  
class QuantizationConfig:
    """Configuration for QuantEase quantization."""
    
    # Bit width
    num_bits: int = 4
    
    # Quantization strategy
    strategy: Literal["tensor", "channel", "group"] = "group"
    group_size: int = 128
    symmetric: bool = True
    
    # Algorithm settings
    dampening_frac: float = 0.01
    block_size: int = 128
    
    # GPTQ initialization + QuantEase refinement
    do_gptq_init: bool = True
    num_quantease_iter: int = 3
    
    # Activation ordering
    actorder: Optional[Literal["group", "weight"]] = None
    
    # Targets
    targets: Union[str, List[str]] = "Linear"
    ignore: List[str] = field(default_factory=list)


@dataclass
class DistillConfig:
    """Configuration for knowledge distillation training."""
    
    # Models
    teacher_model: str = ""
    
    # Loss function
    loss_type: Literal[
        "forward_kl", "reverse_kl", "js", "combined_kl", "tvd", "skl", "srkl", "fljsd"
    ] = "forward_kl"
    temperature: float = 1.0
    distillation_loss_ratio: float = 0.9
    compile_loss: bool = False
    
    # Loss-specific parameters
    js_beta: float = 0.5  # JSD beta (0=FKL, 1=RKL, 0.5=symmetric)
    skl_alpha: float = 0.1  # Skew KL alpha
    combined_kl_forward_ratio: float = 0.5  # Combined KL forward ratio
    tvd_log_scale: bool = False  # TVD log scale
    
    # Sampling method
    sample_method: Literal["supervised", "on_policy", "sequence_level"] = "supervised"
    sample_fraction: float = 1.0
    max_new_tokens: int = 100
    sample_temperature: float = 0.8
    include_prompt_loss: bool = False
    
    # Training hyperparameters
    learning_rate: float = 2e-5
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    
    # Optimizer
    optimizer: Literal["adamw", "adamw_schedulefree"] = "adamw_schedulefree"
    
    # LoRA settings
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    # Efficiency
    use_liger: bool = True
    enable_gradient_checkpointing: bool = True
    cpu_offload: bool = False
    
    # Validation
    val_check_interval: int = 10
    val_include_distill_loss: bool = False
    save_on_best_validation: bool = True
    
    def __post_init__(self):
        if self.teacher_model:
            assert 0.0 <= self.distillation_loss_ratio <= 1.0
            assert self.temperature > 0.0
            assert 0.0 <= self.sample_fraction <= 1.0
            assert self.max_new_tokens > 0
            assert self.sample_temperature > 0.0
            
            if self.loss_type == "js":
                assert 0.0 <= self.js_beta <= 1.0
            if self.loss_type == "combined_kl":
                assert 0.0 < self.combined_kl_forward_ratio < 1.0


@dataclass
class DataConfig:
    """Configuration for training data."""
    
    dataset: str = "allenai/c4"
    data_path: Optional[str] = None
    max_length: int = 2048
    batch_size: int = 4
    n_train: int = 10000
    n_val: int = 1000
    return_prompt_input_ids: bool = False


@dataclass
class CompressionPipelineConfig:
    """Full compression pipeline configuration."""
    
    # Model
    model: str = ""
    output_dir: str = ""
    
    # Pipeline stages (set to None to skip)
    distill: Optional[DistillConfig] = None
    prune: Optional[PruningConfig] = None
    quantize: Optional[QuantizationConfig] = None
    
    # Calibration data (shared across one-shot stages)
    calibration: CalibrationDataConfig = field(default_factory=CalibrationDataConfig)
    
    # Training data (for distillation)
    data: DataConfig = field(default_factory=DataConfig)
    
    def __post_init__(self):
        assert self.model, "model is required"
        assert self.output_dir, "output_dir is required"


# =============================================================================
# Loss function registry (mirrors fmchisel)
# =============================================================================

DISTILL_LOSS_TYPES = {
    "forward_kl": "Forward KL divergence (student -> teacher)",
    "reverse_kl": "Reverse KL divergence (teacher -> student)", 
    "js": "Jensen-Shannon divergence",
    "combined_kl": "Combined forward + reverse KL",
    "tvd": "Total Variation Distance",
    "skl": "Skew KL divergence",
    "srkl": "Skew Reverse KL divergence",
    "fljsd": "Fused Linear JSD (Liger kernel)",
}

# =============================================================================
# Pruning method registry
# =============================================================================

PRUNING_METHODS = {
    "alps": "ALPS - Improved optimization for sparse pruning (NeurIPS 2024)",
    "osscar": "OSSCAR - One-shot structured pruning (ICML 2024)",
    "sparsegpt": "SparseGPT - via llmcompressor",
    "wanda": "Wanda - via llmcompressor",
}
