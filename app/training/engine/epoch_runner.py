"""
Epoch Runner Module for Aegis Quantum AI (Task 4.3).

Executes full training and validation epoch iterations over PyTorch DataLoaders.
"""

import time
from typing import Dict, Any, Optional
import torch
from torch.utils.data import DataLoader

from app.training.engine.batch_processor import BatchProcessor
from app.training.engine.metrics_tracker import MetricsTracker
from app.core.logging import logger


class EpochRunner:
    """
    Epoch Runner.

    Iterates over training and validation DataLoaders, accumulating loss, metrics, and timing.

    Parameters
    ----------
    batch_processor : BatchProcessor
        Instantiated BatchProcessor.
    metrics_tracker : MetricsTracker
        Instantiated MetricsTracker.
    """

    def __init__(
        self,
        batch_processor: BatchProcessor,
        metrics_tracker: MetricsTracker,
    ) -> None:
        self.batch_processor = batch_processor
        self.metrics_tracker = metrics_tracker

    def run_train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        epoch: int = 1,
    ) -> Dict[str, Any]:
        """
        Executes single full training epoch.

        Parameters
        ----------
        dataloader : DataLoader
        optimizer : torch.optim.Optimizer
        epoch : int, default=1

        Returns
        -------
        Dict[str, Any]
            Training epoch metrics dictionary.
        """
        self.metrics_tracker.reset()
        start_time = time.time()

        total_batches = len(dataloader)
        grad_norms = []

        for batch_idx, batch in enumerate(dataloader):
            res = self.batch_processor.process_train_batch(batch, optimizer)
            self.metrics_tracker.update(
                logits_or_probs=res["logits"],
                targets=res["targets"],
                loss_val=res["loss"],
            )
            grad_norms.append(res["grad_norm"])

        elapsed_sec = time.time() - start_time
        epoch_metrics = self.metrics_tracker.compute_epoch_metrics(elapsed_sec=elapsed_sec)
        epoch_metrics["avg_grad_norm"] = round(float(sum(grad_norms) / max(len(grad_norms), 1)), 4)
        epoch_metrics["epoch_time_sec"] = round(elapsed_sec, 2)

        return epoch_metrics

    def run_val_epoch(
        self,
        dataloader: DataLoader,
        epoch: int = 1,
    ) -> Dict[str, Any]:
        """
        Executes single full validation epoch.

        Parameters
        ----------
        dataloader : DataLoader
        epoch : int, default=1

        Returns
        -------
        Dict[str, Any]
            Validation epoch metrics dictionary.
        """
        self.metrics_tracker.reset()
        start_time = time.time()

        for batch_idx, batch in enumerate(dataloader):
            res = self.batch_processor.process_val_batch(batch)
            self.metrics_tracker.update(
                logits_or_probs=res["logits"],
                targets=res["targets"],
                loss_val=res["loss"],
            )

        elapsed_sec = time.time() - start_time
        val_metrics = self.metrics_tracker.compute_epoch_metrics(elapsed_sec=elapsed_sec)
        val_metrics["epoch_time_sec"] = round(elapsed_sec, 2)

        return val_metrics
