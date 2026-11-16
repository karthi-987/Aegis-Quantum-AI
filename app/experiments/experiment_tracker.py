"""
Experiment Tracker Module for Aegis Quantum AI (Tasks 5.6 + 6.3).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Epoch-by-Epoch Metric Tracking:
Records training loss, validation loss, accuracy, precision, recall, F1, learning rate,
epoch timing, memory footprint, GPU utilization, and checkpoint file references per epoch.
"""

import csv
import json
import os
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field, asdict

from app.experiments.experiment_utils import safe_json_serialize, get_utc_timestamp
from app.core.logging import logger


@dataclass
class EpochMetricRecord:
    """
    Epoch metric record dataclass.
    """

    epoch: int
    train_loss: float
    val_loss: float
    train_acc: float = 0.0
    val_acc: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    learning_rate: float = 0.0
    epoch_time_sec: float = 0.0
    memory_mb: float = 0.0
    gpu_utilization: float = 0.0
    checkpoint_path: str = ""
    timestamp: str = field(default_factory=get_utc_timestamp)

    def to_dict(self) -> Dict[str, Any]:
        return safe_json_serialize(asdict(self))


class ExperimentTracker:
    """
    Tracks and logs epoch-by-epoch training performance and resource utilization.

    Supports both Task 6.3 API (log_epoch) and Task 5.6 API (log_epoch_metrics).
    """

    def __init__(self, metrics_dir: Optional[str] = None, output_dir: Optional[str] = None) -> None:
        # Support both kwarg names
        resolved_dir = metrics_dir or output_dir or "results/metrics"
        self.metrics_dir = os.path.abspath(resolved_dir)
        os.makedirs(self.metrics_dir, exist_ok=True)
        self.history: List[EpochMetricRecord] = []
        self._raw_history: List[Dict[str, Any]] = []  # Task 5.6 compat

    # ------------------------------------------------------------------
    # Task 6.3 API
    # ------------------------------------------------------------------

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float = 0.0,
        val_acc: float = 0.0,
        precision: float = 0.0,
        recall: float = 0.0,
        f1_score: float = 0.0,
        learning_rate: float = 0.0,
        epoch_time_sec: float = 0.0,
        memory_mb: float = 0.0,
        gpu_utilization: float = 0.0,
        checkpoint_path: str = "",
    ) -> EpochMetricRecord:
        """
        Logs a single epoch metrics record and updates persisted files.
        """
        record = EpochMetricRecord(
            epoch=epoch,
            train_loss=float(train_loss),
            val_loss=float(val_loss),
            train_acc=float(train_acc),
            val_acc=float(val_acc),
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1_score),
            learning_rate=float(learning_rate),
            epoch_time_sec=float(epoch_time_sec),
            memory_mb=float(memory_mb),
            gpu_utilization=float(gpu_utilization),
            checkpoint_path=str(checkpoint_path),
        )
        self.history.append(record)
        self.save_metrics()
        return record

    def save_metrics(self) -> Tuple[str, str]:
        """
        Saves metrics history to JSON (epoch_metrics.json) and CSV (epoch_metrics.csv).
        """
        json_path = os.path.join(self.metrics_dir, "epoch_metrics.json")
        csv_path = os.path.join(self.metrics_dir, "epoch_metrics.csv")

        # Save JSON
        data = [r.to_dict() for r in self.history]
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        # Save CSV
        if data:
            fieldnames = list(data[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data)

        return json_path, csv_path

    def get_summary(self) -> Dict[str, Any]:
        """Returns best metrics summary across history."""
        if not self.history:
            return {}

        best_val_loss = min(r.val_loss for r in self.history)
        best_val_acc = max(r.val_acc for r in self.history)
        best_f1 = max(r.f1_score for r in self.history)

        return {
            "total_epochs": len(self.history),
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(best_val_acc, 4),
            "best_f1_score": round(best_f1, 4),
            "last_epoch": self.history[-1].epoch,
        }

    # ------------------------------------------------------------------
    # Task 5.6 backward-compatible API
    # ------------------------------------------------------------------

    def log_epoch_metrics(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        learning_rate: float = 0.0,
        duration_sec: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Task 5.6 API: logs epoch metrics from dicts and persists training_history.csv.

        Parameters
        ----------
        epoch : int
        train_metrics : Dict[str, float]
        val_metrics : Dict[str, float]
        learning_rate : float
        duration_sec : float

        Returns
        -------
        Dict[str, Any]
        """
        record_dict = {
            "epoch": epoch,
            "train_loss": train_metrics.get("loss", 0.0),
            "val_loss": val_metrics.get("loss", 0.0),
            "train_accuracy": train_metrics.get("accuracy", 0.0),
            "val_accuracy": val_metrics.get("accuracy", 0.0),
            "learning_rate": learning_rate,
            "duration_sec": duration_sec,
            "timestamp": get_utc_timestamp(),
        }

        self._raw_history.append(record_dict)

        # Persist to CSV
        csv_path = os.path.join(self.metrics_dir, "training_history.csv")
        fieldnames = list(record_dict.keys())
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(record_dict)

        return record_dict
