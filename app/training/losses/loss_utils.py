"""
Loss Utilities Module for Aegis Quantum AI (Task 4.4).

Provides input validation, NaN/Inf anomaly detection, shape checks, and loss statistics calculations.
"""

from typing import Dict, Any, Tuple, Optional
import torch
from app.core.logging import logger


def validate_logits_and_labels(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: Optional[int] = None,
) -> None:
    """
    Validates logit and target label tensor dimensions, shapes, and index ranges.

    Parameters
    ----------
    logits : torch.Tensor
        Model output logits tensor of shape (B, num_classes).
    labels : torch.Tensor
        Target class labels tensor of shape (B,).
    num_classes : Optional[int], default=None

    Raises
    ------
    ValueError
        If tensor shapes or index ranges are invalid.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"Logits must be a PyTorch Tensor, got {type(logits).__name__}.")

    if not isinstance(labels, torch.Tensor):
        raise TypeError(f"Labels must be a PyTorch Tensor, got {type(labels).__name__}.")

    if logits.dim() != 2:
        raise ValueError(f"Logits must be a 2D tensor of shape (batch_size, num_classes), got shape {tuple(logits.shape)}.")

    if labels.dim() != 1:
        raise ValueError(f"Labels must be a 1D tensor of shape (batch_size,), got shape {tuple(labels.shape)}.")

    if logits.size(0) != labels.size(0):
        raise ValueError(
            f"Batch size mismatch: Logits batch size {logits.size(0)} does not match Labels batch size {labels.size(0)}."
        )

    C = num_classes or logits.size(1)
    if (labels < 0).any() or (labels >= C).any():
        min_lbl = labels.min().item()
        max_lbl = labels.max().item()
        raise ValueError(f"Target label indices out of bounds for {C} classes: min={min_lbl}, max={max_lbl}.")


def detect_invalid_loss(loss_tensor: torch.Tensor) -> Tuple[bool, bool]:
    """
    Scans loss tensor for NaN or Inf anomalies.

    Parameters
    ----------
    loss_tensor : torch.Tensor

    Returns
    -------
    Tuple[bool, bool]
        (has_nan, has_inf)
    """
    has_nan = torch.isnan(loss_tensor).any().item()
    has_inf = torch.isinf(loss_tensor).any().item()

    if has_nan:
        logger.warning("[LossUtils] NaN detected in loss tensor!")
    if has_inf:
        logger.warning("[LossUtils] Inf detected in loss tensor!")

    return bool(has_nan), bool(has_inf)


def calculate_loss_statistics(loss_tensor: torch.Tensor) -> Dict[str, float]:
    """Calculates min, max, mean, and std metrics for loss tensor."""
    with torch.no_grad():
        loss_flat = loss_tensor.detach().view(-1).float()
        return {
            "loss_mean": round(float(loss_flat.mean().item()), 4),
            "loss_std": round(float(loss_flat.std().item()), 4) if loss_flat.numel() > 1 else 0.0,
            "loss_min": round(float(loss_flat.min().item()), 4),
            "loss_max": round(float(loss_flat.max().item()), 4),
        }


def safe_loss_backward(loss: torch.Tensor) -> None:
    """Executes loss.backward() with prior NaN/Inf check."""
    has_nan, has_inf = detect_invalid_loss(loss)
    if has_nan or has_inf:
        raise ValueError("Cannot perform backward pass on NaN or Inf loss tensor.")
    loss.backward()
