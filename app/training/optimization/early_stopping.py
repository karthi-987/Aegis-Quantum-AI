"""
Early Stopping Module for Aegis Quantum AI (Task 4.5).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Why Early Stopping Prevents Overfitting:
In deep learning and hybrid quantum-classical training, models continue to minimize empirical training loss
after reaching peak generalization performance, resulting in over-memorization of noise.
Early Stopping monitors validation metrics (val_loss, Accuracy, F1-Score) and halts training when no improvement
exceeds delta for P consecutive epochs, optionally restoring the best model weights.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from app.core.logging import logger


class EarlyStopping:
    """
    Early Stopping Monitor.

    Monitors target metric and stops training when performance stops improving.

    Parameters
    ----------
    patience : int, default=10
        Number of epochs to wait for improvement before halting training.
    minimum_delta : float, default=1e-4
        Minimum required improvement delta.
    restore_best_weights : bool, default=True
        Whether to restore best model weights upon early stopping.
    monitor : str, default='val_loss'
        Target metric name to monitor ('val_loss', 'val_acc', 'val_f1').
    mode : str, default='min'
        Optimization direction ('min' for loss, 'max' for accuracy/f1).

    Raises
    ------
    ValueError
        If patience <= 0 or mode is unsupported.
    """

    def __init__(
        self,
        patience: int = 10,
        minimum_delta: float = 1e-4,
        restore_best_weights: bool = True,
        monitor: str = "val_loss",
        mode: str = "min",
    ) -> None:
        if patience <= 0:
            raise ValueError(f"patience must be a positive integer, got {patience}.")

        mode_clean = mode.strip().lower()
        if mode_clean not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode}.")

        self.patience = patience
        self.minimum_delta = float(minimum_delta)
        self.restore_best_weights = restore_best_weights
        self.monitor = monitor
        self.mode = mode_clean

        self.patience_counter = 0
        self.best_epoch = 0
        self.best_metric = float("inf") if self.mode == "min" else float("-inf")
        self.best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        self.stopped_epoch = 0

    def step(self, current_metric: float, model: Optional[nn.Module] = None, epoch: int = 0) -> bool:
        """
        Evaluates current metric value and updates patience counter.

        Parameters
        ----------
        current_metric : float
            Current epoch validation metric value.
        model : Optional[nn.Module], default=None
            PyTorch model to cache weights if improvement occurs.
        epoch : int, default=0
            Current epoch number.

        Returns
        -------
        bool
            True if training should stop, False otherwise.
        """
        val = float(current_metric)
        improved = False

        if self.mode == "min":
            if val < (self.best_metric - self.minimum_delta):
                improved = True
        else:
            if val > (self.best_metric + self.minimum_delta):
                improved = True

        if improved:
            self.best_metric = val
            self.best_epoch = epoch
            self.patience_counter = 0

            if self.restore_best_weights and model is not None:
                self.best_state_dict = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
            logger.debug(
                f"[EarlyStopping] Improved '{self.monitor}' to {val:.4f} at epoch {epoch}. Counter reset."
            )
        else:
            self.patience_counter += 1
            logger.debug(
                f"[EarlyStopping] No improvement in '{self.monitor}' (val={val:.4f}, best={self.best_metric:.4f}). "
                f"Counter: {self.patience_counter}/{self.patience}"
            )

        if self.patience_counter >= self.patience:
            self.stopped_epoch = epoch
            logger.info(
                f"[EarlyStopping] Triggered at epoch {epoch}! Best '{self.monitor}': {self.best_metric:.4f} "
                f"at epoch {self.best_epoch}."
            )
            if self.restore_best_weights and model is not None and self.best_state_dict is not None:
                model.load_state_dict(self.best_state_dict)
                logger.info(f"[EarlyStopping] Restored best model weights from epoch {self.best_epoch}.")
            return True

        return False

    def get_status(self) -> Dict[str, Any]:
        """Returns EarlyStopping status metadata."""
        return {
            "patience": self.patience,
            "patience_counter": self.patience_counter,
            "best_metric": round(self.best_metric, 4),
            "best_epoch": self.best_epoch,
            "monitor": self.monitor,
            "mode": self.mode,
            "stopped_epoch": self.stopped_epoch,
        }
