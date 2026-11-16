"""
Focal Loss Module for Aegis Quantum AI (Task 4.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
How Focal Loss Improves Minority Attack Detection:
Intrusion detection benchmark datasets (NSL-KDD, CICIDS2017, UNSW-NB15) contain >95% benign network traffic records
and <1% rare attack vectors (U2R, R2L, zero-day exploits).
Focal Loss adds a modulating factor (1 - p_t)^gamma to standard cross-entropy loss.
For easy, well-classified majority samples (p_t ~ 1.0), (1 - p_t)^gamma ~ 0.0, down-weighting their contribution
to gradients and focusing model optimization on hard, misclassified minority threat samples.
"""

from typing import Optional, Union, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from app.training.losses.loss_utils import validate_logits_and_labels


class FocalLoss(nn.Module):
    """
    Multi-Class Focal Loss for Imbalanced Datasets.

    Formula:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Parameters
    ----------
    gamma : float, default=2.0
        Focusing parameter. Higher values increase penalty for hard samples.
    alpha : Optional[Union[float, torch.Tensor]], default=None
        Per-class balancing weight tensor of shape (num_classes,) or scalar float.
    reduction : str, default='mean'
        Loss reduction ('mean', 'sum', 'none').
    eps : float, default=1e-8
        Epsilon for log numerical stability.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[float, torch.Tensor]] = None,
        reduction: str = "mean",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be non-negative, got {gamma}.")

        self.gamma = gamma
        self.reduction = reduction
        self.eps = eps

        if isinstance(alpha, (int, float)):
            self.alpha = float(alpha)
        elif isinstance(alpha, torch.Tensor):
            self.alpha = alpha
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Computes Focal Loss.

        Parameters
        ----------
        logits : torch.Tensor
            Logits of shape (batch_size, num_classes).
        targets : torch.Tensor
            Target class indices of shape (batch_size,).

        Returns
        -------
        torch.Tensor
            Computed scalar loss (or unreduced tensor).
        """
        validate_logits_and_labels(logits, targets)

        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        # Gather p_t (probability of the correct class)
        targets_unsqueezed = targets.unsqueeze(1)
        log_pt = log_probs.gather(1, targets_unsqueezed).squeeze(1)
        pt = probs.gather(1, targets_unsqueezed).squeeze(1)

        # Clamp pt for numerical stability
        pt = torch.clamp(pt, self.eps, 1.0 - self.eps)

        # Modulating factor (1 - p_t)^gamma
        focal_weight = (1.0 - pt) ** self.gamma

        # Loss without alpha
        loss = -focal_weight * log_pt

        # Apply alpha weighting if configured
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha.to(device=logits.device, dtype=logits.dtype).gather(0, targets)
            else:
                alpha_t = self.alpha
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

    def get_metadata(self) -> Dict[str, Any]:
        """Returns loss metadata."""
        return {
            "loss_name": "FocalLoss",
            "gamma": self.gamma,
            "has_alpha": self.alpha is not None,
            "reduction": self.reduction,
        }
