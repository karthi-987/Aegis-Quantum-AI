"""
Compression package — Adaptive Feature Compression (AFC) for Aegis Quantum AI.
"""

from app.ai.compression.feature_attention import FeatureAttention
from app.ai.compression.compression_utils import (
    CompressionConfidenceEstimator,
    validate_compression_dimensions,
)
from app.ai.compression.adaptive_feature_compression import AdaptiveFeatureCompression

__all__ = [
    "FeatureAttention",
    "CompressionConfidenceEstimator",
    "validate_compression_dimensions",
    "AdaptiveFeatureCompression",
]
