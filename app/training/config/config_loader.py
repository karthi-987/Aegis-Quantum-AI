"""
Configuration Loader Module for Aegis Quantum AI (Task 4.1).

Provides JSON, YAML, dictionary serialization, deserialization, comparison, updating, and SHA256 hashing.
"""

import hashlib
import json
import os
from typing import Dict, Any, Tuple, Optional
from app.training.config.training_config import TrainingConfig
from app.core.logging import logger

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


class ConfigLoader:
    """
    Configuration Serialization, Loading, and Hash Manager.

    Supports JSON, YAML (with fallback), dictionary updating, parameter comparison, and SHA256 hashing.
    """

    @staticmethod
    def save_json(config: TrainingConfig, file_path: str) -> None:
        """Saves TrainingConfig to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(config.to_dict(), f, indent=4)
        logger.debug(f"[ConfigLoader] Saved JSON config to '{file_path}'.")

    @staticmethod
    def load_json(file_path: str) -> TrainingConfig:
        """Loads TrainingConfig from JSON file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Config JSON file not found at '{file_path}'.")
        with open(file_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return TrainingConfig.from_dict(d)

    @staticmethod
    def save_yaml(config: TrainingConfig, file_path: str) -> None:
        """Saves TrainingConfig to YAML file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        config_dict = config.to_dict()

        if HAS_YAML:
            with open(file_path, "w", encoding="utf-8") as f:
                yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
        else:
            # Fallback to formatted text if PyYAML is not installed
            with open(file_path, "w", encoding="utf-8") as f:
                for k, v in config_dict.items():
                    f.write(f"{k}: {v}\n")
        logger.debug(f"[ConfigLoader] Saved YAML config to '{file_path}'.")

    @staticmethod
    def load_yaml(file_path: str) -> TrainingConfig:
        """Loads TrainingConfig from YAML file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Config YAML file not found at '{file_path}'.")

        if HAS_YAML:
            with open(file_path, "r", encoding="utf-8") as f:
                d = yaml.safe_load(f)
        else:
            # Simple text parsing fallback
            d = {}
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.strip().split(":", 1)
                        v_str = v.strip()
                        # Cast basic types
                        if v_str.lower() in ("true", "false"):
                            d[k.strip()] = v_str.lower() == "true"
                        elif v_str.isdigit():
                            d[k.strip()] = int(v_str)
                        else:
                            try:
                                d[k.strip()] = float(v_str)
                            except ValueError:
                                d[k.strip()] = v_str

        return TrainingConfig.from_dict(d)

    @staticmethod
    def update_config(config: TrainingConfig, overrides: Dict[str, Any]) -> TrainingConfig:
        """
        Creates a new TrainingConfig instance with updated parameter values.

        Parameters
        ----------
        config : TrainingConfig
            Original configuration object.
        overrides : Dict[str, Any]
            Dictionary of parameter overrides.

        Returns
        -------
        TrainingConfig
            Updated and validated configuration object.
        """
        d = config.to_dict()
        d.update(overrides)
        return TrainingConfig.from_dict(d)

    @staticmethod
    def compare_configs(config1: TrainingConfig, config2: TrainingConfig) -> Dict[str, Tuple[Any, Any]]:
        """
        Compares two configurations and returns parameter differences.

        Parameters
        ----------
        config1 : TrainingConfig
        config2 : TrainingConfig

        Returns
        -------
        Dict[str, Tuple[Any, Any]]
            Dictionary mapping parameter names to (val1, val2) tuples for differing values.
        """
        d1 = config1.to_dict()
        d2 = config2.to_dict()
        diffs = {}
        all_keys = set(d1.keys()).union(set(d2.keys()))

        for k in all_keys:
            v1 = d1.get(k)
            v2 = d2.get(k)
            if v1 != v2:
                diffs[k] = (v1, v2)

        return diffs

    @staticmethod
    def generate_config_hash(config: TrainingConfig) -> str:
        """
        Generates deterministic SHA256 hash string for hyperparameter payload (excluding transient timestamp).

        Parameters
        ----------
        config : TrainingConfig

        Returns
        -------
        str
            64-character SHA256 hex string.
        """
        d = config.to_dict()
        d.pop("timestamp", None)
        # Sort keys to ensure deterministic JSON payload string
        json_str = json.dumps(d, sort_keys=True)
        return hashlib.sha256(json_str.encode("utf-8")).hexdigest()
