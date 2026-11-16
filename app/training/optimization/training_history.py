"""
Training History Module for Aegis Quantum AI (Task 4.5).

Stores epoch loss, accuracy, precision, recall, F1, learning rate, and hardware performance metrics.
Supports CSV and JSON export for IEEE publication figures and statistical tables.
"""

import json
import os
from typing import Dict, Any, List, Optional
import pandas as pd
from app.core.logging import logger


class TrainingHistory:
    """
    Training History Recorder.

    Records epoch-by-epoch metrics and exports structured history data to CSV and JSON formats.
    """

    def __init__(self) -> None:
        self.history_records: List[Dict[str, Any]] = []

    def record_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """
        Records single epoch metrics.

        Parameters
        ----------
        epoch : int
            Epoch index.
        metrics : Dict[str, Any]
            Metrics dictionary.
        """
        record = {"epoch": epoch}
        record.update(metrics)
        self.history_records.append(record)

    def to_dataframe(self) -> pd.DataFrame:
        """Converts history to pandas DataFrame."""
        return pd.DataFrame(self.history_records)

    def to_csv(self, filepath: str) -> None:
        """Saves history to CSV file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(filepath, index=False)
        logger.debug(f"[TrainingHistory] Exported training history CSV to '{filepath}'.")

    def to_json(self, filepath: str) -> None:
        """Saves history to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.history_records, f, indent=4)
        logger.debug(f"[TrainingHistory] Exported training history JSON to '{filepath}'.")

    def get_summary(self) -> Dict[str, Any]:
        """Returns summary statistics of training history."""
        if not self.history_records:
            return {}

        df = self.to_dataframe()
        summary = {"total_epochs": len(df)}

        for col in df.columns:
            if col != "epoch" and pd.api.types.is_numeric_dtype(df[col]):
                summary[f"min_{col}"] = round(float(df[col].min()), 4)
                summary[f"max_{col}"] = round(float(df[col].max()), 4)

        return summary
