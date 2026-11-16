"""
Trial Logger Module for Aegis Quantum AI (Tasks 5.3 + 6.4).

Records trial parameters, loss, accuracy, F1, execution times, and memory footprints into trial_history.csv.
"""

import os
from typing import Dict, Any, List
import pandas as pd
from app.optimization.optimization_utils import ensure_dir, safe_json_serialize
from app.optimization.optimization_history import OptimizationHistory
from app.core.logging import logger


class TrialLogger:
    """
    Hyperparameter Trial History Logger.

    Appends trial statistics to trial_history.csv.
    """

    def __init__(self, output_dir: str = "results/optimization") -> None:
        self.output_dir = ensure_dir(output_dir)
        self.csv_path = os.path.join(self.output_dir, "trial_history.csv")
        self.history = OptimizationHistory(output_dir=self.output_dir)
        self.trials: List[Dict[str, Any]] = []

    def log_trial(
        self,
        trial_number: int,
        params: Dict[str, Any],
        val_loss: float,
        val_acc: float = 0.0,
        val_f1: float = 0.0,
        duration_sec: float = 0.0,
        status: str = "COMPLETE",
    ) -> Dict[str, Any]:
        """
        Logs single trial statistics and appends row to trial_history.csv.
        """
        metrics = {
            "val_loss": round(float(val_loss), 4),
            "val_acc": round(float(val_acc), 4),
            "val_f1": round(float(val_f1), 4),
        }
        self.history.record_trial(
            trial_id=trial_number,
            configuration=params,
            metrics=metrics,
            training_time_sec=duration_sec,
            status=status,
        )

        record = {
            "trial_number": trial_number,
            "status": status,
            "val_loss": round(float(val_loss), 4),
            "val_acc": round(float(val_acc), 4),
            "val_f1": round(float(val_f1), 4),
            "duration_sec": round(float(duration_sec), 2),
        }
        record.update(safe_json_serialize(params))
        self.trials.append(record)

        df = pd.DataFrame([record])
        header = not os.path.exists(self.csv_path)
        df.to_csv(self.csv_path, mode="a", index=False, header=header)

        logger.debug(f"[TrialLogger] Recorded trial #{trial_number} ({status}) | val_loss={val_loss:.4f}")
        return record
