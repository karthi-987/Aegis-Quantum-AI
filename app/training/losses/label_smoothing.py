"""
Label Smoothing Cross Entropy Loss Module for Aegis Quantum AI (Task 4.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Why Label Smoothing Improves Probability Calibration:
Deep neural networks trained with one-hot targets suffer from overconfidence, producing uncalibrated probability estimates.
Label smoothing softens target distributions: q_k = (1 - epsilon) * 1(k=y) + epsilon / K.
This regularizes logits, prevents extreme weight growth, and improves probability calibration for downstream decision making.
"""

from typing import Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from app.training.losses.loss_utils import validate_logits_and_labels


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label Smoothing Cross Entropy Loss.

    Parameters
    ----------
    smoothing : float, default=0.1
        Smoothing factor epsilon in range [0.0, 1.0).
    weights : Optional[torch.Tensor], default=None
        Per-class loss weight tensor of shape (num_classes,).
    reduction : str, default='mean'
        Loss reduction ('mean', 'sum', 'none').
    """

    def __init__(
        self,
        smoothing: float = 0.1,
        weights: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if not 0.0 <= smoothing < 1.0:
            raise ValueError(f"smoothing factor must be in range [0.0, 1.0), got {smoothing}.")

        self.smoothing = smoothing
        self.weights = weights
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Computes Label Smoothing Cross Entropy Loss.

        Parameters
        ----------
        logits : torch.Tensor
            Logits tensor of shape (batch_size, num_classes).
        targets : torch.Tensor
            Target class indices of shape (batch_size,).

        Returns
        -------
        torch.Tensor
            Computed scalar loss (or unreduced tensor).
        """
        validate_logits_and_labels(logits, targets)

        num_classes = logits.size(1)
        log_probs = F.log_softmax(logits, dim=-1)

        # Smooth targets distribution: (1 - eps) * one_hot + eps / K
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / num_classes)
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing + (self.smoothing / num_classes))

        loss = (-smooth_targets * log_probs).sum(dim=-1)

        if self.weights is not None:
            w = self.weights.to(device=logits.device, dtype=logits.dtype)
            weight_per_sample = w.gather(0, targets)
            loss = loss * weight_per_sample

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

    def get_metadata(self) -> Dict[str, Any]:
        """Returns loss metadata."""
        return {
            "loss_name": "LabelSmoothingCrossEntropy",
            "smoothing": self.smoothing,
            "has_weights": self.weights is not None,
            "reduction": self.reduction,
        }
