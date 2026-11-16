"""
Optimization History Module for Aegis Quantum AI (Task 6.4 - Module 6).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Comprehensive Trial Telemetry & State Persistence:
Tracks detailed per-trial telemetry:
- trial ID, hyperparameter configuration, metric dictionary
- training duration, hardware metadata, memory footprint
- checkpoint file references, best epoch, trial ranking
Supports export to JSON, CSV, and SQLite database file formats.
"""

import csv
import json
import os
import sqlite3
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict

from app.optimization.optimization_utils import ensure_dir, safe_json_serialize, compute_statistics


@dataclass
class TrialHistoryRecord:
    """Dataclass holding telemetry record for a single optimization trial."""

    trial_id: str
    configuration: Dict[str, Any]
    metrics: Dict[str, float]
    training_time_sec: float = 0.0
    hardware: str = "CPU"
    memory_mb: float = 0.0
    checkpoint_path: str = ""
    best_epoch: int = 1
    ranking: int = 0
    status: str = "COMPLETE"

    def to_dict(self) -> Dict[str, Any]:
        """Converts record to JSON-serializable dictionary."""
        d = {
            "trial_id": self.trial_id,
            "status": self.status,
            "training_time_sec": self.training_time_sec,
            "hardware": self.hardware,
            "memory_mb": self.memory_mb,
            "checkpoint_path": self.checkpoint_path,
            "best_epoch": self.best_epoch,
            "ranking": self.ranking,
        }
        d.update(safe_json_serialize(self.metrics))
        d.update(safe_json_serialize(self.configuration))
        return d


class OptimizationHistory:
    """
    Optimization History manager tracking all trial executions and exporting to JSON, CSV, SQLite.
    """

    def __init__(self, output_dir: str = "results/optimization") -> None:
        self.output_dir = ensure_dir(output_dir)
        self.records: List[TrialHistoryRecord] = []

    def record_trial(
        self,
        trial_id: Union[int, str],
        configuration: Dict[str, Any],
        metrics: Dict[str, float],
        training_time_sec: float = 0.0,
        hardware: str = "CPU",
        memory_mb: float = 0.0,
        checkpoint_path: str = "",
        best_epoch: int = 1,
        status: str = "COMPLETE",
    ) -> TrialHistoryRecord:
        """Records a new trial telemetry entry."""
        rec = TrialHistoryRecord(
            trial_id=str(trial_id),
            configuration=safe_json_serialize(configuration),
            metrics=safe_json_serialize(metrics),
            training_time_sec=float(training_time_sec),
            hardware=str(hardware),
            memory_mb=float(memory_mb),
            checkpoint_path=str(checkpoint_path),
            best_epoch=int(best_epoch),
            status=str(status),
        )
        self.records.append(rec)
        self._update_rankings()
        return rec

    def _update_rankings(self, target_metric: str = "val_loss", direction: str = "minimize") -> None:
        """Updates rankings of all recorded trials."""
        def get_val(r: TrialHistoryRecord) -> float:
            return float(r.metrics.get(target_metric, 999.0 if direction == "minimize" else -999.0))

        reverse = (direction == "maximize")
        sorted_recs = sorted(self.records, key=get_val, reverse=reverse)
        for rank, r in enumerate(sorted_recs, 1):
            r.ranking = rank

    def get_best_record(self, target_metric: str = "val_loss", direction: str = "minimize") -> Optional[TrialHistoryRecord]:
        """Returns top-ranked trial record."""
        if not self.records:
            return None
        self._update_rankings(target_metric=target_metric, direction=direction)
        return min(self.records, key=lambda r: r.ranking)

    def export_json(self, filename: str = "optimization_history.json") -> str:
        """Exports history records to JSON file."""
        path = os.path.join(self.output_dir, filename)
        data = [r.to_dict() for r in self.records]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        return path

    def export_csv(self, filename: str = "optimization_history.csv") -> str:
        """Exports history records to CSV file."""
        path = os.path.join(self.output_dir, filename)
        if not self.records:
            with open(path, "w", encoding="utf-8") as f:
                f.write("trial_id,status\n")
            return path

        dicts = [r.to_dict() for r in self.records]
        fieldnames = list(dicts[0].keys())

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(dicts)

        return path

    def export_sqlite(self, filename: str = "optimization_history.db") -> str:
        """Exports history records to SQLite database."""
        db_path = os.path.join(self.output_dir, filename)
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trial_history (
                trial_id TEXT PRIMARY KEY,
                status TEXT,
                training_time_sec REAL,
                hardware TEXT,
                memory_mb REAL,
                checkpoint_path TEXT,
                best_epoch INTEGER,
                ranking INTEGER,
                configuration_json TEXT,
                metrics_json TEXT
            )
        """)

        for r in self.records:
            cursor.execute("""
                INSERT OR REPLACE INTO trial_history (
                    trial_id, status, training_time_sec, hardware, memory_mb,
                    checkpoint_path, best_epoch, ranking, configuration_json, metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                r.trial_id, r.status, r.training_time_sec, r.hardware, r.memory_mb,
                r.checkpoint_path, r.best_epoch, r.ranking,
                json.dumps(r.configuration), json.dumps(r.metrics)
            ))

        conn.commit()
        conn.close()
        return db_path
