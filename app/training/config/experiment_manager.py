"""
Experiment Manager Module for Aegis Quantum AI (Task 4.1).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Why Experiment Tracking is Required for IEEE Publications:
Peer-reviewed scientific journals require comprehensive provenance for all experimental results:
exact hyperparameter manifests, software dependency snapshots (PyTorch, PennyLane, CUDA), hardware environment
specifications, and immutable experiment directory structures.
"""

from datetime import datetime, timezone
import json
import os
import platform
import sys
import uuid
from typing import Dict, Any, Optional
import torch

from app.training.config.training_config import TrainingConfig
from app.training.config.config_loader import ConfigLoader
from app.training.config.device_manager import DeviceManager
from app.core.logging import logger

try:
    import pennylane as qml
    PENNYLANE_VER = qml.__version__
except ImportError:
    PENNYLANE_VER = "Not Installed"

try:
    import psutil
    RAM_GB = round(psutil.virtual_memory().total / (1024 ** 3), 2)
except ImportError:
    RAM_GB = "Unknown"


class ExperimentManager:
    """
    Experiment Directory & Environment Provenance Manager.

    Creates standardized experiment directory trees and records environment metadata for IEEE publication standards.

    Parameters
    ----------
    base_dir : str, default='experiments'
        Root directory for saving experiments.
    experiment_name : str, default='threat_detection_exp'
        Name tag of the experiment.
    """

    def __init__(
        self,
        base_dir: str = "experiments",
        experiment_name: str = "threat_detection_exp",
    ) -> None:
        self.base_dir = os.path.abspath(base_dir)
        self.experiment_name = experiment_name
        self.experiment_id = self._generate_experiment_id()
        self.experiment_dir = os.path.join(self.base_dir, self.experiment_id)

    def _generate_experiment_id(self) -> str:
        """Generates unique experiment ID string: EXP_YYYYMMDD_HHMMSS_XXXX."""
        now_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        rand_short = uuid.uuid4().hex[:4].upper()
        return f"EXP_{now_str}_{rand_short}"

    def setup_experiment(
        self,
        config: TrainingConfig,
        model_config: Optional[Any] = None,
    ) -> Dict[str, str]:
        """
        Creates experiment subdirectories and saves configuration and system provenance files.

        Parameters
        ----------
        config : TrainingConfig
            Training configuration object.
        model_config : Optional[Any], default=None
            Optional model configuration object.

        Returns
        -------
        Dict[str, str]
            Dictionary of created directory paths.
        """
        subdirs = {
            "root": self.experiment_dir,
            "checkpoints": os.path.join(self.experiment_dir, "checkpoints"),
            "logs": os.path.join(self.experiment_dir, "logs"),
            "plots": os.path.join(self.experiment_dir, "plots"),
            "configs": os.path.join(self.experiment_dir, "configs"),
            "predictions": os.path.join(self.experiment_dir, "predictions"),
            "metrics": os.path.join(self.experiment_dir, "metrics"),
            "reports": os.path.join(self.experiment_dir, "reports"),
        }

        # Create all subdirectories
        for d in subdirs.values():
            os.makedirs(d, exist_ok=True)

        # 1. Save Training Configuration
        config_path = os.path.join(subdirs["configs"], "training_config.json")
        ConfigLoader.save_json(config, config_path)

        # 2. Save Model Configuration if provided
        if model_config is not None and hasattr(model_config, "to_json_file"):
            model_config_path = os.path.join(subdirs["configs"], "model_config.json")
            model_config.to_json_file(model_config_path)

        # 3. Gather and Save System Metadata
        sys_info = self.get_system_metadata(config)
        sys_info_path = os.path.join(subdirs["configs"], "system_info.json")
        with open(sys_info_path, "w", encoding="utf-8") as f:
            json.dump(sys_info, f, indent=4)

        # 4. Save Experiment Metadata Manifest
        exp_meta = {
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "config_hash": ConfigLoader.generate_config_hash(config),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "paths": subdirs,
        }
        exp_meta_path = os.path.join(subdirs["configs"], "experiment_meta.json")
        with open(exp_meta_path, "w", encoding="utf-8") as f:
            json.dump(exp_meta, f, indent=4)

        logger.info(f"[ExperimentManager] Created experiment '{self.experiment_id}' at '{self.experiment_dir}'.")
        return subdirs

    def get_system_metadata(self, config: TrainingConfig) -> Dict[str, Any]:
        """
        Gathers system, software environment, hardware, and quantum provenance metadata.

        Parameters
        ----------
        config : TrainingConfig

        Returns
        -------
        Dict[str, Any]
            System environment metadata dictionary.
        """
        dev_info = DeviceManager.get_device_info(
            device_preference=config.device, gpu_id=config.gpu_id
        )

        return {
            "python_version": sys.version,
            "pytorch_version": torch.__version__,
            "pennylane_version": PENNYLANE_VER,
            "cuda_version": torch.version.cuda or "N/A",
            "operating_system": platform.platform(),
            "processor": platform.processor(),
            "total_ram_gb": RAM_GB,
            "hardware_device": dev_info,
            "quantum_backend": config.device_name if hasattr(config, "device_name") else "default.qubit",
            "environment_timestamp": datetime.now(timezone.utc).isoformat(),
        }
