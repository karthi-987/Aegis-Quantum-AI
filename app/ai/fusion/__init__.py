"""
Fusion Package for Aegis Quantum AI (Task 3.6).

Provides Residual Hybrid Fusion (RHF) and adaptive gating modules.
"""

from app.ai.fusion.fusion_gate import FusionGate
from app.ai.fusion.fusion_utils import (
    AdaptiveFusionLayer,
    ResidualPathway,
    FusionConfidenceCalculator,
)
from app.ai.fusion.residual_hybrid_fusion import ResidualHybridFusion

__all__ = [
    "FusionGate",
    "AdaptiveFusionLayer",
    "ResidualPathway",
    "FusionConfidenceCalculator",
    "ResidualHybridFusion",
]
