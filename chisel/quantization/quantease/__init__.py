"""
QuantEase quantization module.

QuantEase uses GPTQ initialization followed by coordinate descent
refinement for improved low-bit quantization accuracy.

Reference:
    Behdin et al., "QuantEase: Optimization-based quantization for 
    language models", arXiv 2023
"""
from chisel.quantization.quantease.modifier import QuantEaseModifier
from chisel.quantization.quantease.quantize import quantize_module

__all__ = ["QuantEaseModifier", "quantize_module"]
