"""
Optimizer Factory Module for Aegis Quantum AI (Task 4.3).

Constructs PyTorch optimizers based on TrainingConfig parameters.
"""

from typing import Dict, Any, List
import torch
import torch.nn as nn
from app.training.config.training_config import TrainingConfig
from app.core.logging import logger


class OptimizerFactory:
    """
    Optimizer Factory.

    Instantiates and configures PyTorch optimizers (Adam, AdamW, SGD, RMSprop).
    """

    ALLOWED_OPTIMIZERS = {"adam", "adamw", "sgd", "rmsprop"}

    @classmethod
    def create_optimizer(
        cls,
        model: nn.Module,
        config: TrainingConfig,
    ) -> torch.optim.Optimizer:
        """
        Creates PyTorch optimizer configured with learning rate and weight decay.

        Parameters
        ----------
        model : nn.Module
            Target model.
        config : TrainingConfig
            Training configuration object.

        Returns
        -------
        torch.optim.Optimizer
            Instantiated PyTorch optimizer.

        Raises
        ------
        ValueError
            If optimizer type is unsupported.
        """
        opt_type = config.optimizer.strip().lower()

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("Model has no trainable parameters for optimizer initialization.")

        lr = config.learning_rate
        weight_decay = config.weight_decay

        if opt_type == "adam":
            optimizer = torch.optim.Adam(
                trainable_params, lr=lr, weight_decay=weight_decay
            )
        elif opt_type == "adamw":
            optimizer = torch.optim.AdamW(
                trainable_params, lr=lr, weight_decay=weight_decay
            )
        elif opt_type == "sgd":
            optimizer = torch.optim.SGD(
                trainable_params, lr=lr, momentum=0.9, weight_decay=weight_decay
            )
        elif opt_type == "rmsprop":
            optimizer = torch.optim.RMSprop(
                trainable_params, lr=lr, weight_decay=weight_decay
            )
        else:
            raise ValueError(
                f"Unsupported optimizer '{config.optimizer}'. Allowed: {sorted(list(cls.ALLOWED_OPTIMIZERS))}."
            )

        logger.info(
            f"[OptimizerFactory] Initialized '{opt_type.upper()}' optimizer | lr={lr} | weight_decay={weight_decay}"
        )
        return optimizer
