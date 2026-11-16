"""
Learning Rate Warmup Scheduler Module for Aegis Quantum AI (Task 4.5).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Benefits of Learning Rate Warmup for Transformer and Quantum Training:
At training initialization, random weights in multi-head Transformer self-attention and PennyLane VQC parameters
create large, unstable gradients. WarmupScheduler gradually ramps learning rate from near-zero to base learning rate
eta_base over W warmup steps, stabilizing early gradient trajectories before transitioning into base scheduler decay.
"""

from typing import Optional, Any
import torch
import torch.optim as optim
from app.core.logging import logger


class WarmupScheduler:
    """
    Learning Rate Warmup Scheduler.

    Ramps learning rate linearly or via cosine curve for warmup_steps before delegating to base LR scheduler.

    Parameters
    ----------
    optimizer : optim.Optimizer
        Target PyTorch optimizer.
    warmup_steps : int, default=100
        Number of warmup steps.
    base_scheduler : Optional[Any], default=None
        Base PyTorch LR scheduler to execute post-warmup.
    mode : str, default='linear'
        Warmup interpolation mode ('linear' or 'cosine').
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_steps: int = 100,
        base_scheduler: Optional[Any] = None,
        mode: str = "linear",
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}.")

        mode_clean = mode.strip().lower()
        if mode_clean not in ("linear", "cosine"):
            raise ValueError(f"mode must be 'linear' or 'cosine', got {mode}.")

        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.base_scheduler = base_scheduler
        self.mode = mode_clean

        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.current_step = 0

        # Initialize learning rates to near zero for first warmup step if warmup_steps > 0
        if self.warmup_steps > 0:
            self._set_lr(0.0)

    def _set_lr(self, factor: float) -> None:
        """Sets learning rates of all parameter groups scaled by factor."""
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor

    def step(self, current_step: Optional[int] = None) -> float:
        """
        Steps warmup scheduler.

        Parameters
        ----------
        current_step : Optional[int], default=None

        Returns
        -------
        float
            Current primary learning rate value.
        """
        if current_step is not None:
            self.current_step = current_step
        else:
            self.current_step += 1

        if self.warmup_steps > 0 and self.current_step <= self.warmup_steps:
            if self.mode == "linear":
                factor = float(self.current_step) / float(self.warmup_steps)
            else:  # cosine warmup
                import math
                factor = 0.5 * (1.0 - math.cos(math.pi * float(self.current_step) / float(self.warmup_steps)))

            self._set_lr(factor)
        else:
            if self.base_scheduler is not None:
                if not isinstance(self.base_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.base_scheduler.step()

        return float(self.optimizer.param_groups[0]["lr"])

    def get_last_lr(self) -> float:
        """Returns current learning rate."""
        return float(self.optimizer.param_groups[0]["lr"])
