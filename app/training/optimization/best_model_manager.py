"""
Best Model Manager Module for Aegis Quantum AI (Task 4.5).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Importance of Saving the Best Model Instead of the Last Model:
Training trajectories fluctuate; the final epoch weights rarely correspond to peak generalization performance.
BestModelManager tracks best validation loss, highest accuracy, and best F1 score, saving distinct checkpoint artifacts
(best_validation_loss.pt, best_accuracy.pt, best_f1.pt, latest_checkpoint.pt).
"""

import os
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
from app.ai.model.checkpoint import CheckpointManager
from app.core.logging import logger


class BestModelManager:
    """
    Best Model Manager.

    Monitors validation metrics across epochs and automatically persists distinct checkpoint artifacts.

    Parameters
    ----------
    checkpoint_dir : str
        Directory destination for saving checkpoints.
    experiment_id : str, default='EXP_DEFAULT'
        Experiment identifier.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        experiment_id: str = "EXP_DEFAULT",
    ) -> None:
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.experiment_id = experiment_id

        self.best_loss = float("inf")
        self.best_acc = float("-inf")
        self.best_f1 = float("-inf")

        self.best_loss_epoch = 0
        self.best_acc_epoch = 0
        self.best_f1_epoch = 0

    def update(
        self,
        model: nn.Module,
        epoch: int,
        val_loss: float,
        val_acc: float = 0.0,
        val_f1: float = 0.0,
        optimizer: Optional[torch.optim.Optimizer] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, bool]:
        """
        Evaluates current epoch metrics and saves updated best checkpoints.

        Parameters
        ----------
        model : nn.Module
        epoch : int
        val_loss : float
        val_acc : float, default=0.0
        val_f1 : float, default=0.0
        optimizer : Optional[torch.optim.Optimizer], default=None
        extra_metadata : Optional[Dict[str, Any]], default=None

        Returns
        -------
        Dict[str, bool]
            Flags indicating which best checkpoints were updated:
            - is_best_loss: bool
            - is_best_acc: bool
            - is_best_f1: bool
        """
        extra = extra_metadata or {}
        extra["experiment_id"] = self.experiment_id
        if optimizer is not None:
            extra["optimizer_state"] = optimizer.state_dict()

        updates = {"is_best_loss": False, "is_best_acc": False, "is_best_f1": False}

        # 1. Best Loss
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_loss_epoch = epoch
            updates["is_best_loss"] = True
            save_path = os.path.join(self.checkpoint_dir, "best_validation_loss.pt")
            CheckpointManager.save_checkpoint(
                model=model, save_path=save_path, epoch=epoch, best_val_score=val_loss, extra_metadata=extra
            )

        # 2. Best Accuracy
        if val_acc > self.best_acc:
            self.best_acc = val_acc
            self.best_acc_epoch = epoch
            updates["is_best_acc"] = True
            save_path = os.path.join(self.checkpoint_dir, "best_accuracy.pt")
            CheckpointManager.save_checkpoint(
                model=model, save_path=save_path, epoch=epoch, best_val_score=val_acc, extra_metadata=extra
            )

        # 3. Best F1 Score
        if val_f1 > self.best_f1:
            self.best_f1 = val_f1
            self.best_f1_epoch = epoch
            updates["is_best_f1"] = True
            save_path = os.path.join(self.checkpoint_dir, "best_f1.pt")
            CheckpointManager.save_checkpoint(
                model=model, save_path=save_path, epoch=epoch, best_val_score=val_f1, extra_metadata=extra
            )

        # 4. Latest Checkpoint
        latest_path = os.path.join(self.checkpoint_dir, "latest_checkpoint.pt")
        CheckpointManager.save_checkpoint(
            model=model, save_path=latest_path, epoch=epoch, best_val_score=val_loss, extra_metadata=extra
        )

        return updates

    def load_best_model(
        self,
        model: nn.Module,
        metric: str = "loss",
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """
        Loads specified best model checkpoint weights into model.

        Parameters
        ----------
        model : nn.Module
        metric : str, default='loss'
            Metric checkpoint to load ('loss', 'accuracy', 'f1', 'latest').
        device : str, default='cpu'

        Returns
        -------
        Dict[str, Any]
            Checkpoint metadata.
        """
        metric_clean = metric.strip().lower()
        if metric_clean in ("loss", "val_loss"):
            filename = "best_validation_loss.pt"
        elif metric_clean in ("accuracy", "acc", "val_acc"):
            filename = "best_accuracy.pt"
        elif metric_clean in ("f1", "f1_score", "val_f1"):
            filename = "best_f1.pt"
        else:
            filename = "latest_checkpoint.pt"

        save_path = os.path.join(self.checkpoint_dir, filename)
        if not os.path.exists(save_path):
            # Fallback to general best_model.pt if available
            save_path = os.path.join(self.checkpoint_dir, "best_model.pt")

        loaded_model, meta = CheckpointManager.load_checkpoint(save_path, device=device)
        model.load_state_dict(loaded_model.state_dict())
        logger.info(f"[BestModelManager] Loaded best model '{filename}' from '{save_path}'.")
        return meta
