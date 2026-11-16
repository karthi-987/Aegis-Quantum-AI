"""
Gradient Accumulation Manager Module for Aegis Quantum AI (Task 4.5).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
How Gradient Accumulation Simulates Large-Batch Optimization:
GradientAccumulationManager divides total target batch size (e.g. 128) into K smaller micro-batches (e.g. 16),
accumulating gradients over K forward/backward passes before invoking optimizer.step().
This enables large-batch optimization on memory-constrained GPUs without OOM errors.
"""

import torch
from app.core.logging import logger


class GradientAccumulationManager:
    """
    Gradient Accumulation Manager.

    Scales loss by 1/accumulation_steps and determines optimizer step execution boundaries.

    Parameters
    ----------
    accumulation_steps : int, default=1
        Number of micro-batches to accumulate before stepping optimizer.

    Raises
    ------
    ValueError
        If accumulation_steps <= 0.
    """

    def __init__(self, accumulation_steps: int = 1) -> None:
        if accumulation_steps <= 0:
            raise ValueError(f"accumulation_steps must be a positive integer, got {accumulation_steps}.")

        self.accumulation_steps = accumulation_steps

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """
        Scales loss by 1 / accumulation_steps to preserve gradient magnitude.

        Parameters
        ----------
        loss : torch.Tensor

        Returns
        -------
        torch.Tensor
            Scaled loss tensor.
        """
        if self.accumulation_steps > 1:
            return loss / self.accumulation_steps
        return loss

    def should_step(self, step_idx: int, is_last_batch: bool = False) -> bool:
        """
        Determines whether the current step is an accumulation boundary requiring optimizer step.

        Parameters
        ----------
        step_idx : int
            Zero-indexed micro-batch index within epoch.
        is_last_batch : bool, default=False
            Whether current micro-batch is the final batch in epoch.

        Returns
        -------
        bool
            True if optimizer step should execute, False otherwise.
        """
        if self.accumulation_steps <= 1:
            return True

        if (step_idx + 1) % self.accumulation_steps == 0 or is_last_batch:
            return True

        return False
