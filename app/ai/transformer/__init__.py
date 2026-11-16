"""
Transformer Package for Aegis Quantum AI.

Provides modular Transformer Encoder layers customized for cybersecurity threat intelligence.
"""

from app.ai.transformer.positional_encoding import PositionalEncoding
from app.ai.transformer.multihead_attention import MultiHeadSelfAttention
from app.ai.transformer.feed_forward import PositionwiseFeedForward
from app.ai.transformer.threat_feature_enhancement import ThreatFeatureEnhancement
from app.ai.transformer.transformer_encoder import (
    TransformerEncoderLayer,
    TransformerEncoder,
)

__all__ = [
    "PositionalEncoding",
    "MultiHeadSelfAttention",
    "PositionwiseFeedForward",
    "ThreatFeatureEnhancement",
    "TransformerEncoderLayer",
    "TransformerEncoder",
]
