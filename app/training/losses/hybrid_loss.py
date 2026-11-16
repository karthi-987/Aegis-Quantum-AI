"""
Hybrid Loss Module for Aegis Quantum AI (Task 4.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Benefits of Hybrid Loss in Hybrid Quantum-Classical Learning:
Combining Focal Loss (for hard minority sample mining) and Label Smoothing Cross Entropy (for calibrated uncertainty estimation)
via L_hybrid = lambda_a * L_focal + lambda_b * L_smoothed ensures balanced gradient flow through both classical
multi-head attention blocks and variational quantum circuits.
"""

from typing import Dict, Any
import torch
import torch.nn as nn
from app.training.losses.loss_utils import validate_logits_and_labels


class HybridLoss(nn.Module):
    """
    Hybrid Convex Combination Loss.

    Formula:
        L_hybrid = lambda_a * Loss_A(logits, targets) + lambda_b * Loss_B(logits, targets)

    Parameters
    ----------
    loss_a : nn.Module
        First component loss module.
    loss_b : nn.Module
        Second component loss module.
    lambda_a : float, default=0.5
        Linear weighting coefficient for Loss_A.
    lambda_b : float, default=0.5
        Linear weighting coefficient for Loss_B.
    """

    def __init__(
        self,
        loss_a: nn.Module,
        loss_b: nn.Module,
        lambda_a: float = 0.5,
        lambda_b: float = 0.5,
    ) -> None:
        super().__init__()
        self.loss_a = loss_a
        self.loss_b = loss_b
        self.lambda_a = float(lambda_a)
        self.lambda_b = float(lambda_b)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Computes weighted hybrid combination loss.

        Parameters
        ----------
        logits : torch.Tensor
        targets : torch.Tensor

        Returns
        -------
        torch.Tensor
            Scalar combined loss.
        """
        validate_logits_and_labels(logits, targets)

        val_a = self.loss_a(logits, targets)
        val_b = self.loss_b(logits, targets)

        return self.lambda_a * val_a + self.lambda_b * val_b

    def get_metadata(self) -> Dict[str, Any]:
        """Returns hybrid loss metadata."""
        meta_a = self.loss_a.get_metadata() if hasattr(self.loss_a, "get_metadata") else {"loss_name": type(self.loss_a).__name__}
        meta_b = self.loss_b.get_metadata() if hasattr(self.loss_b, "get_metadata") else {"loss_name": type(self.loss_b).__name__}

        return {
            "loss_name": "HybridLoss",
            "lambda_a": self.lambda_a,
            "lambda_b": self.lambda_b,
            "component_a": meta_a,
            "component_b": meta_b,
        }
