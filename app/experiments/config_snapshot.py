"""
Configuration Snapshot Module for Aegis Quantum AI (Tasks 5.6 + 6.3).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Hyperparameter & Architecture Configuration Snapshotting:
Captures and persists full configuration state dicts for TrainingConfig, AegisModelConfig,
DatasetConfig, OptimizerConfig, SchedulerConfig, LossConfig, QuantumConfig, and FusionConfig as JSON.
"""

import json
import os
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Optional, Union

from app.experiments.experiment_utils import safe_json_serialize, compute_dict_hash
from app.core.logging import logger


class ConfigurationSnapshot:
    """
    Captures, validates, and persists complete multi-level configuration snapshots.

    Supports both Task 6.3 instance API and Task 5.6 class-method API.
    """

    def __init__(self, config_data: Optional[Dict[str, Any]] = None) -> None:
        self.config_dict: Dict[str, Any] = config_data.copy() if config_data else {}

    @classmethod
    def from_configs(
        cls,
        model_config: Optional[Any] = None,
        training_config: Optional[Any] = None,
        extra_configs: Optional[Dict[str, Any]] = None,
    ) -> "ConfigurationSnapshot":
        """
        Creates ConfigurationSnapshot by merging model, training, and custom configs.
        """
        merged: Dict[str, Any] = {}

        for key, cfg in [("model_config", model_config), ("training_config", training_config)]:
            if cfg is not None:
                if hasattr(cfg, "to_dict"):
                    merged[key] = cfg.to_dict()
                elif is_dataclass(cfg):
                    merged[key] = asdict(cfg)
                elif isinstance(cfg, dict):
                    merged[key] = cfg

        if extra_configs:
            for k, v in extra_configs.items():
                if hasattr(v, "to_dict"):
                    merged[k] = v.to_dict()
                elif is_dataclass(v):
                    merged[k] = asdict(v)
                else:
                    merged[k] = v

        return cls(merged)

    def compute_config_hash(self) -> str:
        """Computes deterministic SHA256 checksum of config."""
        return compute_dict_hash(self.config_dict)

    def save(self, save_dir: str, filename: str = "config_snapshot.json") -> str:
        """
        Persists configuration snapshot dictionary to JSON file inside save_dir.
        """
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.abspath(os.path.join(save_dir, filename))

        payload = {
            "config_hash": self.compute_config_hash(),
            "configurations": safe_json_serialize(self.config_dict),
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        logger.info(f"[ConfigurationSnapshot] Saved config snapshot -> '{filepath}'")
        return filepath

    @classmethod
    def load(cls, filepath: str) -> "ConfigurationSnapshot":
        """Loads ConfigurationSnapshot from JSON file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Config snapshot file not found at '{filepath}'.")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        configs = data.get("configurations", data)
        return cls(configs)

    # ------------------------------------------------------------------
    # Task 5.6 backward-compatible class-method API
    # ------------------------------------------------------------------

    @classmethod
    def save_snapshot(
        cls,
        training_config: Optional[Any] = None,
        model_config: Optional[Any] = None,
        output_dir: str = "results/experiments",
        **extra_configs: Any,
    ) -> str:
        """
        Task 5.6 API: saves config snapshot as class method.

        Parameters
        ----------
        training_config : Optional[Any]
        model_config : Optional[Any]
        output_dir : str, default='results/experiments'

        Returns
        -------
        str
            Saved file path.
        """
        merged: Dict[str, Any] = {}

        for key, cfg in [("training_config", training_config), ("model_config", model_config)]:
            if cfg is not None:
                if hasattr(cfg, "to_dict"):
                    merged[key] = cfg.to_dict()
                elif is_dataclass(cfg):
                    merged[key] = asdict(cfg)
                elif isinstance(cfg, dict):
                    merged[key] = cfg

        for k, v in extra_configs.items():
            merged[k] = safe_json_serialize(v) if not isinstance(v, (dict, str, int, float, bool)) else v

        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, "config_snapshot.json")

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(merged), f, indent=4)

        return filepath

    @classmethod
    def load_snapshot(cls, filepath: str) -> Dict[str, Any]:
        """
        Task 5.6 API: loads config snapshot and returns raw dict.

        Parameters
        ----------
        filepath : str

        Returns
        -------
        Dict[str, Any]
        """
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)


# Task 5.6 alias
ConfigSnapshot = ConfigurationSnapshot
