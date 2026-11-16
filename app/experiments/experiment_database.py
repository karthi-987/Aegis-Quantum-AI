"""
Experiment Database Module for Aegis Quantum AI (Tasks 5.6 + 6.3).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Searchable Experiment Index & Comparison Database:
Maintains a local JSON index database enabling search queries by model, dataset, accuracy,
date, or ID, alongside experiment ranking and side-by-side comparison matrix generation.
"""

import json
import os
from typing import Dict, Any, List, Optional
from datetime import datetime

from app.experiments.experiment_utils import safe_json_serialize, ensure_experiment_dir
from app.core.logging import logger


class ExperimentDatabase:
    """
    Searchable local database index for Aegis experiments.

    Supports both Task 6.3 register/search API and Task 5.6 add/search/filter API.
    """

    def __init__(self, db_path: str = "experiments/experiment_database.json") -> None:
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.records: List[Dict[str, Any]] = []
        self._records_dict: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        """Loads database from JSON file."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.records = data
                    self._records_dict = {r.get("experiment_id", r.get("exp_id", "")): r for r in data}
                elif isinstance(data, dict):
                    self._records_dict = data
                    self.records = list(data.values())
            except Exception as exc:
                logger.warning(f"[ExperimentDatabase] Failed to load DB file: {exc}")

    def _save(self) -> None:
        """Persists database records to JSON file."""
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(self.records), f, indent=2)

    # Alias
    save = _save

    # ------------------------------------------------------------------
    # Task 6.3 API
    # ------------------------------------------------------------------

    def register_experiment(
        self,
        exp_id: str,
        metadata: Dict[str, Any],
        summary_metrics: Dict[str, Any],
        config: Dict[str, Any],
        exp_dir: str,
    ) -> Dict[str, Any]:
        """
        Registers an experiment record into the database (Task 6.3).
        """
        entry = {
            "exp_id": exp_id,
            "experiment_id": exp_id,  # Dual-key for backward compatibility
            "exp_dir": os.path.abspath(exp_dir) if exp_dir else "",
            "timestamp": metadata.get("timestamp_utc", ""),
            "model_version": config.get("model_config", {}).get("version", "v1.0") if isinstance(config, dict) else "v1.0",
            "dataset_name": config.get("training_config", {}).get("dataset_name", "NSL-KDD") if isinstance(config, dict) else "NSL-KDD",
            "metrics": summary_metrics,
            "metadata": metadata,
            "config": config,
        }
        self.records.append(entry)
        self._records_dict[exp_id] = entry
        self._save()
        logger.info(f"[ExperimentDatabase] Registered experiment '{exp_id}' in DB.")
        return entry

    def search_by_id(self, exp_id: str) -> Optional[Dict[str, Any]]:
        """Finds experiment record by ID."""
        return self._records_dict.get(exp_id)

    def search_by_accuracy(self, min_acc: float) -> List[Dict[str, Any]]:
        """Filters experiments with best_val_acc >= min_acc."""
        results = []
        for rec in self.records:
            acc = rec.get("metrics", {}).get("best_val_acc", 0.0)
            if acc >= min_acc:
                results.append(rec)
        return results

    def search_by_model(self, model_version_query: str) -> List[Dict[str, Any]]:
        """Filters experiments matching model version query string."""
        return [
            r for r in self.records
            if model_version_query.lower() in str(r.get("model_version", "")).lower()
        ]

    def search_by_dataset(self, dataset_query: str) -> List[Dict[str, Any]]:
        """Filters experiments matching dataset query string."""
        return [
            r for r in self.records
            if dataset_query.lower() in str(r.get("dataset_name", "")).lower()
        ]

    def rank_experiments(self, metric_key: str = "best_f1_score", reverse: bool = True) -> List[Dict[str, Any]]:
        """Ranks experiments sorted by specified metric key."""
        records_list = list(self.records)
        records_list.sort(
            key=lambda r: float(r.get("metrics", {}).get(metric_key, 0.0)),
            reverse=reverse,
        )
        return records_list

    # ------------------------------------------------------------------
    # Task 5.6 backward-compatible API
    # ------------------------------------------------------------------

    def add_experiment(self, record: Dict[str, Any]) -> None:
        """
        Task 5.6 API: adds an experiment record dict to the database.
        """
        self.records.append(record)
        exp_id = record.get("experiment_id", record.get("exp_id", ""))
        if exp_id:
            self._records_dict[exp_id] = record
        self._save()

    def search_experiments(self, query: str) -> List[Dict[str, Any]]:
        """
        Task 5.6 API: text search across all string values in records.
        """
        results = []
        for rec in self.records:
            rec_str = json.dumps(safe_json_serialize(rec), default=str).lower()
            if query.lower() in rec_str:
                results.append(rec)
        return results

    def filter_experiments(self, min_accuracy: float = 0.0) -> List[Dict[str, Any]]:
        """
        Task 5.6 API: filter experiments by minimum accuracy.
        """
        results = []
        for rec in self.records:
            acc = rec.get("evaluation_metrics", rec.get("metrics", {})).get("accuracy", 0.0)
            if acc >= min_accuracy:
                results.append(rec)
        return results

    def get_leaderboard(self, metric: str = "accuracy", top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Task 5.6 API: returns top-k experiments ranked by metric.
        """
        def _get_metric(rec: Dict[str, Any]) -> float:
            return float(rec.get("evaluation_metrics", rec.get("metrics", {})).get(metric, 0.0))

        sorted_recs = sorted(self.records, key=_get_metric, reverse=True)
        return sorted_recs[:top_k]

    def compare_experiments(self, exp_ids: List[str]) -> Any:
        """
        Compares experiments by ID list. Returns list (Task 5.6) or dict (Task 6.3).
        """
        matches = []
        for rec in self.records:
            rec_id = rec.get("experiment_id", rec.get("exp_id", ""))
            if rec_id in exp_ids:
                matches.append(rec)
        return matches
