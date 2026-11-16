"""
JSON Logger Module for Aegis Quantum AI (Task 5.2).

Exports experiment.json, training_summary.json, evaluation.json, and hardware.json.
"""

import json
import os
from typing import Dict, Any
from app.experiment.experiment_utils import ensure_dir, safe_json_serialize, generate_timestamp_str
from app.core.logging import logger


class JSONLogger:
    """
    JSON Experiment Provenance Logger.

    Exports experiment.json, training_summary.json, evaluation.json, and hardware.json.
    """

    def __init__(self, output_dir: str = "results/experiments") -> None:
        self.output_dir = ensure_dir(output_dir)

    def log_experiment_metadata(self, experiment_id: str, config: Dict[str, Any]) -> str:
        """Saves experiment.json."""
        file_path = os.path.join(self.output_dir, "experiment.json")
        data = {
            "experiment_id": experiment_id,
            "timestamp": generate_timestamp_str(),
            "configuration": config,
        }
        self._write_json(file_path, data)
        return file_path

    def log_training_summary(self, summary_data: Dict[str, Any]) -> str:
        """Saves training_summary.json."""
        file_path = os.path.join(self.output_dir, "training_summary.json")
        data = {
            "timestamp": generate_timestamp_str(),
            "summary": summary_data,
        }
        self._write_json(file_path, data)
        return file_path

    def log_evaluation_results(self, eval_data: Dict[str, Any]) -> str:
        """Saves evaluation.json."""
        file_path = os.path.join(self.output_dir, "evaluation.json")
        data = {
            "timestamp": generate_timestamp_str(),
            "evaluation": eval_data,
        }
        self._write_json(file_path, data)
        return file_path

    def log_hardware_info(self, hardware_data: Dict[str, Any]) -> str:
        """Saves hardware.json."""
        file_path = os.path.join(self.output_dir, "hardware.json")
        data = {
            "timestamp": generate_timestamp_str(),
            "hardware": hardware_data,
        }
        self._write_json(file_path, data)
        return file_path

    @staticmethod
    def _write_json(file_path: str, data: Dict[str, Any]) -> None:
        """Helper writing JSON-serializable dictionary to file."""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(data), f, indent=4)
