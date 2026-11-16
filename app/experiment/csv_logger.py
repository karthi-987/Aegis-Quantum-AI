"""
CSV Logger Module for Aegis Quantum AI (Task 5.2).

Automatically logs training_log.csv, validation_log.csv, test_results.csv, and metrics.csv.
"""

import os
from typing import Dict, Any, List
import pandas as pd
from app.experiment.experiment_utils import ensure_dir, safe_json_serialize
from app.core.logging import logger


class CSVLogger:
    """
    CSV Experiment Telemetry Logger.

    Records epoch-by-epoch metrics into training_log.csv, validation_log.csv, test_results.csv, and metrics.csv.
    """

    def __init__(self, output_dir: str = "results/experiments") -> None:
        self.output_dir = ensure_dir(output_dir)

        self.train_log_path = os.path.join(self.output_dir, "training_log.csv")
        self.val_log_path = os.path.join(self.output_dir, "validation_log.csv")
        self.test_log_path = os.path.join(self.output_dir, "test_results.csv")
        self.metrics_log_path = os.path.join(self.output_dir, "metrics.csv")

    def log_training_row(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Appends single epoch row to training_log.csv."""
        row = {"epoch": epoch}
        row.update(safe_json_serialize(metrics))
        self._append_row(self.train_log_path, row)

    def log_validation_row(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Appends single epoch row to validation_log.csv."""
        row = {"epoch": epoch}
        row.update(safe_json_serialize(metrics))
        self._append_row(self.val_log_path, row)

    def log_test_row(self, metrics: Dict[str, Any]) -> None:
        """Appends test evaluation metrics row to test_results.csv."""
        row = safe_json_serialize(metrics)
        self._append_row(self.test_log_path, row)

    def log_combined_metrics_row(self, step: int, metrics: Dict[str, Any]) -> None:
        """Appends general metrics row to metrics.csv."""
        row = {"step": step}
        row.update(safe_json_serialize(metrics))
        self._append_row(self.metrics_log_path, row)

    @staticmethod
    def _append_row(file_path: str, row_dict: Dict[str, Any]) -> None:
        """Helper appending dictionary row to target CSV file."""
        df = pd.DataFrame([row_dict])
        header = not os.path.exists(file_path)
        df.to_csv(file_path, mode="a", index=False, header=header)
