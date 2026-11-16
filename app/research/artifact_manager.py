"""
Artifact Manager Module for Aegis Quantum AI (Task 6.7 - Module 7).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Standardizes experiment folder hierarchy and manages experiment zip, restore, clone, and deletion.
"""

import os
import shutil
from typing import Dict, Any, List, Optional

from app.research.research_utils import (
    ensure_dir,
    archive_directory_to_zip,
    validate_artifact_directory,
    get_disk_usage_mb,
)


class ArtifactManager:
    """
    Experiment Directory Hierarchy and Research Artifact Manager.
    """

    SUBDIRS = [
        "checkpoints", "metrics", "logs", "figures", "tables",
        "predictions", "confusion_matrix", "roc", "calibration",
        "benchmark", "publication", "metadata", "reports"
    ]

    def __init__(self, base_dir: str = "experiments") -> None:
        self.base_dir = os.path.abspath(base_dir)
        ensure_dir(self.base_dir)

    def get_experiment_dir(self, exp_id: str) -> str:
        """Returns absolute path for experiment directory."""
        return os.path.join(self.base_dir, exp_id)

    def initialize_experiment_structure(self, exp_id: str) -> Dict[str, str]:
        """
        Creates all standardized subdirectories for an experiment ID.
        """
        exp_dir = self.get_experiment_dir(exp_id)
        ensure_dir(exp_dir)

        paths = {"root": exp_dir}
        for sub in self.SUBDIRS:
            sub_path = os.path.join(exp_dir, sub)
            ensure_dir(sub_path)
            paths[sub] = sub_path

        return paths

    def zip_experiment(self, exp_id: str, output_zip_path: Optional[str] = None) -> str:
        """Compresses experiment directory into a ZIP archive file."""
        exp_dir = self.get_experiment_dir(exp_id)
        if not os.path.exists(exp_dir):
            raise FileNotFoundError(f"Experiment directory '{exp_dir}' not found.")

        target_zip = output_zip_path or os.path.join(self.base_dir, f"{exp_id}.zip")
        return archive_directory_to_zip(exp_dir, target_zip)

    def restore_experiment(self, zip_path: str, exp_id: Optional[str] = None) -> str:
        """Restores experiment directory from a ZIP archive file."""
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"ZIP file '{zip_path}' not found.")

        target_id = exp_id or os.path.splitext(os.path.basename(zip_path))[0]
        target_dir = self.get_experiment_dir(target_id)

        shutil.unpack_archive(zip_path, target_dir, "zip")
        return target_dir

    def delete_experiment(self, exp_id: str) -> bool:
        """Deletes experiment directory and contents."""
        exp_dir = self.get_experiment_dir(exp_id)
        if os.path.exists(exp_dir):
            shutil.rmtree(exp_dir)
            return True
        return False

    def clone_experiment(self, source_exp_id: str, target_exp_id: str) -> str:
        """Clones experiment directory artifacts to a new experiment ID."""
        src_dir = self.get_experiment_dir(source_exp_id)
        if not os.path.exists(src_dir):
            raise FileNotFoundError(f"Source experiment directory '{src_dir}' not found.")

        dst_dir = self.get_experiment_dir(target_exp_id)
        if os.path.exists(dst_dir):
            shutil.rmtree(dst_dir)

        shutil.copytree(src_dir, dst_dir)
        return dst_dir

    def validate_experiment_artifacts(self, exp_id: str) -> Dict[str, Any]:
        """Validates artifact directory structure completeness and calculates size."""
        exp_dir = self.get_experiment_dir(exp_id)
        return validate_artifact_directory(exp_dir, self.SUBDIRS)
