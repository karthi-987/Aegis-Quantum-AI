"""
Experiment Tracker Module for Aegis Quantum AI (Task 6.7 - Module 2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Tracks epoch-level training and evaluation metrics, system compute memory, learning rate trajectories,
optimizer state, gradient clipping, mixed precision (AMP), and model hyperparameters.
"""

import os
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple

from app.research.research_utils import safe_write_json, ensure_dir, get_iso_timestamp


@dataclass
class EpochMetricsRecord:
    """Epoch-level metrics and system hardware telemetry record."""

    epoch: int
    train_loss: float
    val_loss: float
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    roc_auc: float = 0.0
    pr_auc: float = 0.0
    mcc: float = 0.0
    epoch_time_sec: float = 0.0
    learning_rate: float = 0.0
    gpu_memory_mb: float = 0.0
    cpu_memory_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperimentTracker:
    """
    Automated Epoch & Batch Metric Tracker.
    """

    def __init__(self, metrics_dir: str = "results/metrics") -> None:
        self.metrics_dir = os.path.abspath(metrics_dir)
        ensure_dir(self.metrics_dir)
        self.epoch_records: List[EpochMetricsRecord] = []
        self.config_metadata: Dict[str, Any] = {}
        self.start_time: float = time.time()

    def log_config(
        self,
        optimizer: str = "AdamW",
        scheduler: str = "CosineAnnealing",
        gradient_clipping: float = 1.0,
        use_amp: bool = False,
        batch_size: int = 32,
        dataset: str = "NSL-KDD",
        model: str = "AegisQuantumAI",
    ) -> Dict[str, Any]:
        """Logs static training pipeline configuration metadata."""
        self.config_metadata = {
            "optimizer": optimizer,
            "scheduler": scheduler,
            "gradient_clipping": gradient_clipping,
            "use_amp": use_amp,
            "batch_size": batch_size,
            "dataset": dataset,
            "model": model,
        }
        return self.config_metadata

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        accuracy: float = 0.0,
        precision: float = 0.0,
        recall: float = 0.0,
        f1: float = 0.0,
        roc_auc: float = 0.0,
        pr_auc: float = 0.0,
        mcc: float = 0.0,
        epoch_time_sec: float = 0.0,
        learning_rate: float = 0.0,
        gpu_memory_mb: float = 0.0,
        cpu_memory_mb: float = 0.0,
    ) -> EpochMetricsRecord:
        """Logs an epoch metrics record and persists history."""
        rec = EpochMetricsRecord(
            epoch=epoch,
            train_loss=float(train_loss),
            val_loss=float(val_loss),
            accuracy=float(accuracy),
            precision=float(precision),
            recall=float(recall),
            f1=float(f1),
            roc_auc=float(roc_auc),
            pr_auc=float(pr_auc),
            mcc=float(mcc),
            epoch_time_sec=float(epoch_time_sec),
            learning_rate=float(learning_rate),
            gpu_memory_mb=float(gpu_memory_mb),
            cpu_memory_mb=float(cpu_memory_mb),
        )
        self.epoch_records.append(rec)
        self.save_metrics()
        return rec

    def save_metrics(self) -> str:
        """Saves metrics history to `epoch_metrics.json`."""
        json_path = os.path.join(self.metrics_dir, "epoch_metrics.json")
        data = {
            "config": self.config_metadata,
            "total_epochs": len(self.epoch_records),
            "total_elapsed_sec": round(time.time() - self.start_time, 2),
            "history": [r.to_dict() for r in self.epoch_records],
        }
        return safe_write_json(data, json_path)

    def get_summary_metrics(self) -> Dict[str, float]:
        """Calculates best validation loss and best accuracy summary."""
        if not self.epoch_records:
            return {}

        best_val_loss = min(r.val_loss for r in self.epoch_records)
        best_acc = max(r.accuracy for r in self.epoch_records)
        last_rec = self.epoch_records[-1]

        return {
            "best_val_loss": best_val_loss,
            "best_accuracy": best_acc,
            "last_train_loss": last_rec.train_loss,
            "last_val_loss": last_rec.val_loss,
            "last_accuracy": last_rec.accuracy,
            "last_f1": last_rec.f1,
            "last_roc_auc": last_rec.roc_auc,
        }
