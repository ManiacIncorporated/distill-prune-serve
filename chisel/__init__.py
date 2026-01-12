"""
Chisel - Model Compression Library.

A comprehensive toolkit for LLM compression including:
- ALPS: Unstructured/N:M pruning via ADMM optimization
- OSSCAR: Structured pruning (MLP neurons, attention heads)
- QuantEase: GPTQ + coordinate descent quantization
- Knowledge distillation with multiple loss functions
"""
from chisel.config import (
    CalibrationDataConfig,
    PruningConfig,
    QuantizationConfig,
    DistillConfig,
    CompressionPipelineConfig,
)

__version__ = "0.1.0"

__all__ = [
    "CalibrationDataConfig",
    "PruningConfig",
    "QuantizationConfig",
    "DistillConfig",
    "CompressionPipelineConfig",
]
