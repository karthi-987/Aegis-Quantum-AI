"""
Cross Entropy Loss Module for Aegis Quantum AI (Task 4.4).

Wrapper around PyTorch nn.CrossEntropyLoss supporting optional class weights and label smoothing.
"""

from typing import Optional, Dict, Any
import torch
import torch.nn as nn
from app.training.losses.loss_utils import validate_logits_and_labels


class AegisCrossEntropyLoss(nn.Module):
    """
    Aegis PyTorch Cross Entropy Loss.

    Parameters
    ----------
    weight : Optional[torch.Tensor], default=None
        Optional per-class loss weight tensor of shape (num_classes,).
    ignore_index : int, default=-100
        Target value index to ignore in loss computation.
    reduction : str, default='mean'
        Loss reduction ('mean', 'sum', 'none').
    label_smoothing : float, default=0.0
        Label smoothing factor in range [0.0, 1.0).
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.reduction = reduction
        self.label_smoothing = label_smoothing

        self.loss_fn = nn.CrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Computes Cross Entropy Loss.

        Parameters
        ----------
        logits : torch.Tensor
            Model predictions tensor of shape (batch_size, num_classes).
        targets : torch.Tensor
            Target class indices tensor of shape (batch_size,).

        Returns
        -------
        torch.Tensor
            Computed scalar loss (or unreduced tensor).
        """
        validate_logits_and_labels(logits, targets)
        return self.loss_fn(logits, targets)

    def get_metadata(self) -> Dict[str, Any]:
        """Returns loss configuration metadata."""
        return {
            "loss_name": "CrossEntropyLoss",
            "label_smoothing": self.label_smoothing,
            "reduction": self.reduction,
        }
