"""
Artifact Manager Module for Aegis Quantum AI (Tasks 5.6 + 6.3).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Structured Artifact Management & Archive Compression:
Organizes generated plots, checkpoints, logs, metrics, predictions, and reports into
standardized subdirectories, maintains provenance tracking indices, and provides zip archiving.
"""

import json
import os
import shutil
import zipfile
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field

from app.experiments.experiment_utils import (
    ensure_experiment_dir,
    compute_file_hash,
    get_utc_timestamp,
    safe_json_serialize,
)
from app.core.logging import logger


@dataclass
class ArtifactRecord:
    """
    Metadata record for a registered experiment artifact.
    """

    category: str
    filename: str
    filepath: str
    size_bytes: int = 0
    checksum: str = ""
    created_at: str = field(default_factory=get_utc_timestamp)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "filename": self.filename,
            "filepath": self.filepath,
            "size_bytes": self.size_bytes,
            "checksum": self.checksum,
            "created_at": self.created_at,
        }


class ArtifactManager:
    """
    Manages experiment directory structure, artifact registration, index saving, and ZIP compression.
    """

    CATEGORIES = ["config", "logs", "metrics", "checkpoints", "plots", "reports", "predictions"]

    def __init__(self, experiment_dir: str) -> None:
        self.exp_dir = ensure_experiment_dir(experiment_dir)
        self.artifacts: List[ArtifactRecord] = []

        # Create subdirectories
        for cat in self.CATEGORIES:
            os.makedirs(os.path.join(self.exp_dir, cat), exist_ok=True)

    # ------------------------------------------------------------------
    # Task 6.3 API
    # ------------------------------------------------------------------

    def register_artifact(
        self,
        category: str,
        source_path_or_filename: str,
        content: Optional[Union[str, bytes]] = None,
    ) -> str:
        """
        Registers (and optionally writes) an artifact in its target category folder.

        Parameters
        ----------
        category : str
        source_path_or_filename : str
        content : Optional[Union[str, bytes]], default=None

        Returns
        -------
        str
            Absolute path to registered artifact.
        """
        cat_dir = os.path.join(self.exp_dir, category if category in self.CATEGORIES else "plots")
        os.makedirs(cat_dir, exist_ok=True)

        if content is not None:
            filename = os.path.basename(source_path_or_filename)
            target_path = os.path.join(cat_dir, filename)
            mode = "wb" if isinstance(content, bytes) else "w"
            with open(target_path, mode) as f:
                f.write(content)
        else:
            if not os.path.exists(source_path_or_filename):
                raise FileNotFoundError(f"Artifact source file '{source_path_or_filename}' not found.")
            filename = os.path.basename(source_path_or_filename)
            target_path = os.path.join(cat_dir, filename)
            if os.path.abspath(source_path_or_filename) != os.path.abspath(target_path):
                shutil.copy2(source_path_or_filename, target_path)

        record = ArtifactRecord(
            category=category,
            filename=filename,
            filepath=os.path.abspath(target_path),
            size_bytes=os.path.getsize(target_path),
            checksum=compute_file_hash(target_path),
        )
        self.artifacts.append(record)
        self.save_index()

        logger.debug(f"[ArtifactManager] Registered artifact -> '{filename}' ({category})")
        return record.filepath

    def save_index(self) -> str:
        """Persists artifact index file artifacts_index.json."""
        index_path = os.path.join(self.exp_dir, "artifacts_index.json")
        data = {
            "total_artifacts": len(self.artifacts),
            "artifacts": [a.to_dict() for a in self.artifacts],
        }
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(data), f, indent=2)
        return index_path

    def compress_experiment(self, zip_filepath: Optional[str] = None) -> str:
        """
        Compresses the entire experiment directory into a ZIP archive.
        """
        target_zip = zip_filepath or f"{self.exp_dir}.zip"
        target_zip = os.path.abspath(target_zip)

        with zipfile.ZipFile(target_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
            for root, _, files in os.walk(self.exp_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, self.exp_dir)
                    zipf.write(file_path, arcname)

        logger.info(f"[ArtifactManager] Compressed experiment to ZIP -> '{target_zip}'")
        return target_zip

    # ------------------------------------------------------------------
    # Task 5.6 backward-compatible API
    # ------------------------------------------------------------------

    def save_artifact(self, category: str, filename: str, content: Any) -> str:
        """
        Task 5.6 API: saves an artifact with auto-serialization.

        Parameters
        ----------
        category : str
            Artifact category (e.g. 'checkpoints', 'configs', 'telemetry').
        filename : str
            Target filename.
        content : Any
            Content to save — supports str, bytes, dict (JSON), DataFrame (CSV).

        Returns
        -------
        str
            Saved file path.
        """
        cat_dir = os.path.join(self.exp_dir, category)
        os.makedirs(cat_dir, exist_ok=True)
        filepath = os.path.join(cat_dir, filename)

        if isinstance(content, bytes):
            with open(filepath, "wb") as f:
                f.write(content)
        elif isinstance(content, dict):
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(safe_json_serialize(content), f, indent=4)
        elif hasattr(content, "to_csv"):  # pandas DataFrame
            content.to_csv(filepath, index=False)
        else:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(str(content))

        record = ArtifactRecord(
            category=category,
            filename=filename,
            filepath=os.path.abspath(filepath),
            size_bytes=os.path.getsize(filepath),
        )
        self.artifacts.append(record)
        return filepath

    def compress_experiment_artifacts(self, zip_filepath: Optional[str] = None) -> str:
        """Task 5.6 API: alias for compress_experiment()."""
        return self.compress_experiment(zip_filepath)
