"""
Learning Rate Scheduler Factory Module for Aegis Quantum AI (Task 4.3).

Constructs PyTorch learning rate schedulers based on TrainingConfig parameters.
"""

from typing import Optional, Dict, Any
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import (
    StepLR,
    CosineAnnealingLR,
    ReduceLROnPlateau,
    ExponentialLR,
    OneCycleLR,
)
from app.training.config.training_config import TrainingConfig
from app.core.logging import logger


class SchedulerFactory:
    """
    Learning Rate Scheduler Factory.

    Instantiates PyTorch learning rate schedulers (CosineAnnealingLR, StepLR, ReduceLROnPlateau, OneCycleLR, ExponentialLR).
    """

    ALLOWED_SCHEDULERS = {"cosine", "step", "reduce_on_plateau", "onecycle", "exponential", "none"}

    @classmethod
    def create_scheduler(
        cls,
        optimizer: optim.Optimizer,
        config: TrainingConfig,
        steps_per_epoch: int = 1,
    ) -> Optional[Any]:
        """
        Creates learning rate scheduler.

        Parameters
        ----------
        optimizer : optim.Optimizer
            Target optimizer.
        config : TrainingConfig
            Training configuration object.
        steps_per_epoch : int, default=1
            Number of steps per epoch (required for OneCycleLR).

        Returns
        -------
        Optional[Any]
            Instantiated LR scheduler or None if scheduler='none'.

        Raises
        ------
        ValueError
            If scheduler type is unsupported.
        """
        sched_type = config.scheduler.strip().lower()

        if sched_type == "none":
            return None

        epochs = config.epochs

        if sched_type == "cosine":
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        elif sched_type == "step":
            step_size = max(1, epochs // 3)
            scheduler = StepLR(optimizer, step_size=step_size, gamma=0.1)
        elif sched_type == "reduce_on_plateau":
            scheduler = ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
            )
        elif sched_type == "onecycle":
            total_steps = epochs * max(1, steps_per_epoch)
            scheduler = OneCycleLR(
                optimizer,
                max_lr=config.learning_rate,
                total_steps=total_steps,
            )
        elif sched_type == "exponential":
            scheduler = ExponentialLR(optimizer, gamma=0.95)
        else:
            raise ValueError(
                f"Unsupported scheduler '{config.scheduler}'. Allowed: {sorted(list(cls.ALLOWED_SCHEDULERS))}."
            )

        logger.info(f"[SchedulerFactory] Initialized '{sched_type.capitalize()}' learning rate scheduler.")
        return scheduler
