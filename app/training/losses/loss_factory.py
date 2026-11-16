"""
Loss Factory Module for Aegis Quantum AI (Task 4.4).

Instantiates loss functions based on TrainingConfig parameters.
"""

from typing import Optional, Dict, Any
import torch
import torch.nn as nn
from app.training.config.training_config import TrainingConfig
from app.training.losses.cross_entropy_loss import AegisCrossEntropyLoss
from app.training.losses.focal_loss import FocalLoss
from app.training.losses.label_smoothing import LabelSmoothingCrossEntropy
from app.training.losses.hybrid_loss import HybridLoss
from app.core.logging import logger


class LossFactory:
    """
    Loss Function Factory.

    Creates and configures PyTorch loss modules driven by TrainingConfig parameters.
    """

    ALLOWED_LOSSES = {"cross_entropy", "bce", "focal_loss", "label_smoothing", "hybrid"}

    @classmethod
    def create_loss(
        cls,
        config: TrainingConfig,
        class_weights: Optional[torch.Tensor] = None,
        num_classes: int = 5,
    ) -> nn.Module:
        """
        Creates loss function module.

        Parameters
        ----------
        config : TrainingConfig
            Training configuration object.
        class_weights : Optional[torch.Tensor], default=None
            Optional per-class weight tensor.
        num_classes : int, default=5
            Number of target classes.

        Returns
        -------
        nn.Module
            Configured PyTorch loss function.

        Raises
        ------
        ValueError
            If loss function is unsupported.
        """
        loss_type = config.loss_function.strip().lower()

        if loss_type not in cls.ALLOWED_LOSSES:
            raise ValueError(
                f"Unsupported loss function '{config.loss_function}'. Allowed: {sorted(list(cls.ALLOWED_LOSSES))}."
            )

        if loss_type == "cross_entropy" or loss_type == "bce":
            loss_fn = AegisCrossEntropyLoss(
                weight=class_weights,
                label_smoothing=getattr(config, "label_smoothing", 0.0),
            )
        elif loss_type == "focal_loss":
            gamma = getattr(config, "focal_gamma", 2.0)
            loss_fn = FocalLoss(
                gamma=gamma,
                alpha=class_weights,
            )
        elif loss_type == "label_smoothing":
            smoothing = getattr(config, "label_smoothing", 0.1)
            loss_fn = LabelSmoothingCrossEntropy(
                smoothing=smoothing if smoothing > 0.0 else 0.1,
                weights=class_weights,
            )
        elif loss_type == "hybrid":
            loss_a = FocalLoss(gamma=2.0, alpha=class_weights)
            loss_b = LabelSmoothingCrossEntropy(smoothing=0.1, weights=class_weights)
            loss_fn = HybridLoss(loss_a=loss_a, loss_b=loss_b, lambda_a=0.5, lambda_b=0.5)

        logger.info(f"[LossFactory] Initialized loss function '{loss_type}' for {num_classes} classes.")
        return loss_fn
