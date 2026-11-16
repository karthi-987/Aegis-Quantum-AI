"""
Gradient Manager Module for Aegis Quantum AI (Task 4.3).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Importance of Gradient Clipping for Transformer and VQC Stability:
Both multi-head Transformer self-attention and PennyLane VQCs (which can suffer from barren plateaus or steep
quantum state landscapes) can generate large gradient spikes. Gradient clipping bounds the maximum norm ||g|| <= grad_clip,
preventing gradient explosion or catastrophic divergence.
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from app.core.logging import logger


class GradientManager:
    """
    Gradient Manager.

    Handles gradient norm calculation, gradient clipping, NaN/Inf anomaly detection, and statistics tracking.
    """

    def __init__(self, max_grad_norm: float = 1.0) -> None:
        self.max_grad_norm = float(max_grad_norm)

    def clip_gradients(self, model: nn.Module) -> float:
        """
        Clips model gradients to max_grad_norm.

        Parameters
        ----------
        model : nn.Module

        Returns
        -------
        float
            Total computed gradient norm before clipping.
        """
        if self.max_grad_norm <= 0.0:
            return 0.0

        parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not parameters:
            return 0.0

        total_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=self.max_grad_norm)
        return float(total_norm.item() if isinstance(total_norm, torch.Tensor) else total_norm)

    def check_gradients(self, model: nn.Module) -> Tuple[bool, bool]:
        """
        Scans model gradients for NaN or Inf values.

        Parameters
        ----------
        model : nn.Module

        Returns
        -------
        Tuple[bool, bool]
            (has_nan, has_inf)
        """
        has_nan = False
        has_inf = False

        for param in model.parameters():
            if param.requires_grad and param.grad is not None:
                if torch.isnan(param.grad).any():
                    has_nan = True
                if torch.isinf(param.grad).any():
                    has_inf = True

        if has_nan:
            logger.warning("[GradientManager] NaN detected in model gradients!")
        if has_inf:
            logger.warning("[GradientManager] Inf detected in model gradients!")

        return has_nan, has_inf

    def get_gradient_stats(self, model: nn.Module) -> Dict[str, float]:
        """Calculates gradient norm and max gradient statistics."""
        parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not parameters:
            return {"grad_norm": 0.0, "max_grad": 0.0}

        total_norm_sq = 0.0
        max_grad_val = 0.0

        for p in parameters:
            param_norm = p.grad.detach().data.norm(2).item()
            total_norm_sq += param_norm ** 2
            max_grad_val = max(max_grad_val, abs(p.grad.detach().data.max().item()))

        grad_norm = total_norm_sq ** 0.5
        return {
            "grad_norm": round(float(grad_norm), 4),
            "max_grad": round(float(max_grad_val), 4),
        }
