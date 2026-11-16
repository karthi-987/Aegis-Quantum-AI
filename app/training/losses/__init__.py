"""
Losses Package for Aegis Quantum AI (Task 4.4).

Provides LossFactory, AegisCrossEntropyLoss, FocalLoss, LabelSmoothingCrossEntropy, HybridLoss,
ClassWeightCalculator, and loss utility functions.
"""

from app.training.losses.loss_factory import LossFactory
from app.training.losses.cross_entropy_loss import AegisCrossEntropyLoss
from app.training.losses.focal_loss import FocalLoss
from app.training.losses.label_smoothing import LabelSmoothingCrossEntropy
from app.training.losses.hybrid_loss import HybridLoss
from app.training.losses.class_weighting import ClassWeightCalculator
from app.training.losses.loss_utils import (
    validate_logits_and_labels,
    detect_invalid_loss,
    calculate_loss_statistics,
    safe_loss_backward,
)

__all__ = [
    "LossFactory",
    "AegisCrossEntropyLoss",
    "FocalLoss",
    "LabelSmoothingCrossEntropy",
    "HybridLoss",
    "ClassWeightCalculator",
    "validate_logits_and_labels",
    "detect_invalid_loss",
    "calculate_loss_statistics",
    "safe_loss_backward",
]
