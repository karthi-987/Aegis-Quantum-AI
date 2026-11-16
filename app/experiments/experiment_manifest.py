"""
Experiment Manifest Generator — Aegis Quantum AI (Task 8.3, Step 18).

Generates:
  results/experiment_manifest.json

Tracks all experiments with hashes, configurations, code versions, hardware, software,
and result file locations for full traceability and reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def compute_dict_hash(d: Dict[str, Any]) -> str:
    """Computes SHA-256 hash of a JSON-serializable dictionary."""
    serialized = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()[:16]


def compute_file_hash(file_path: str) -> str:
    """Computes SHA-256 hash of a file's content."""
    if not os.path.exists(file_path):
        return "file_not_found"
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


class ExperimentManifestManager:
    """
    Manages building and saving the experiment manifest.
    """

    def __init__(self, output_dir: str = "results") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict[str, Any]] = []

    def add_entry(
        self,
        experiment_id: str,
        dataset: str,
        model: str,
        seed: int,
        config: Dict[str, Any],
        hardware_info: Dict[str, Any],
        software_versions: Dict[str, Any],
        result_file: str,
        checkpoint_file: Optional[str] = None,
        dataset_hash: str = "synthetic_calibrated",
        status: str = "COMPLETED",
    ) -> Dict[str, Any]:
        """
        Adds a single experiment entry to the manifest.
        """
        entry = {
            "experiment_id": experiment_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "configuration_hash": compute_dict_hash(config),
            "dataset_hash": dataset_hash,
            "code_version": "v1.0-Task8.3",
            "hardware_summary": {
                "os": hardware_info.get("operating_system", {}).get("system", "Unknown"),
                "cpu": hardware_info.get("cpu", {}).get("model", "Unknown"),
                "gpu": hardware_info.get("gpu", {}).get("selected_device", "cpu"),
            },
            "software_versions": software_versions,
            "checkpoint_hash": compute_file_hash(checkpoint_file) if checkpoint_file else "N/A",
            "result_file": result_file,
            "status": status,
        }
        self.entries.append(entry)
        return entry

    def save_manifest(self) -> str:
        """
        Saves the complete manifest to results/experiment_manifest.json.
        """
        manifest_path = self.output_dir / "experiment_manifest.json"
        manifest_data = {
            "title": "Aegis Quantum AI Experiment Provenance Manifest",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total_experiments": len(self.entries),
            "experiments": self.entries,
        }
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest_data, fh, indent=2)
        print(f"[Manifest] Saved manifest -> {manifest_path}")
        return str(manifest_path.resolve())
