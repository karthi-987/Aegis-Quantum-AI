"""
Hyperparameter Logger Module for Aegis Quantum AI (Task 5.6).

Tracks architecture and training hyperparameter parameters and exports hyperparameters.json.
"""

import json
import os
from typing import Dict, Any, Optional
from app.experiments.experiment_utils import ensure_dir, safe_serialize_json


class HyperparameterLogger:
    """
    Hyperparameter Telemetry Logger.

    Records hyperparameter parameters into hyperparameters.json.
    """

    def __init__(self, output_dir: str = "results/experiments") -> None:
        self.output_dir = ensure_dir(output_dir)
        self.json_path = os.path.join(self.output_dir, "hyperparameters.json")

    def log_hyperparameters(
        self,
        hparams: Dict[str, Any],
        output_file: Optional[str] = None,
    ) -> str:
        """
        Logs hyperparameter dictionary to JSON file.

        Parameters
        ----------
        hparams : Dict[str, Any]
        output_file : Optional[str], default=None

        Returns
        -------
        str
            Saved file path.
        """
        save_path = output_file or self.json_path
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        clean_params = safe_serialize_json(hparams)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(clean_params, f, indent=4)

        return save_path
