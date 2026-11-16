"""
Experiment Manager Module for Aegis Quantum AI (Task 6.7 - Module 1).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Master Research Experiment Orchestrator:
- Assigns experiment IDs (EXP_0001, EXP_0002, ...)
- Coordinates seed initialization via ReproducibilityManager
- Captures environment snapshots & metadata
- Manages artifact directory hierarchy via ArtifactManager
- Persists registry status in ExperimentRegistry
- Manages experiment resume, duplicate, archive, and cross-experiment comparison
"""

import os
import shutil
from typing import Dict, Any, List, Optional

from app.research.research_utils import generate_experiment_id, get_iso_timestamp, safe_write_json
from app.research.metadata_collector import MetadataCollector
from app.research.environment_snapshot import EnvironmentSnapshot
from app.research.reproducibility import ReproducibilityManager
from app.research.artifact_manager import ArtifactManager
from app.research.version_manager import VersionManager
from app.research.experiment_registry import ExperimentRegistry, ExperimentRecord
from app.research.experiment_tracker import ExperimentTracker
from app.core.logging import logger


class ExperimentManager:
    """
    Master Experiment Manager orchestrating full research lifecycle.
    """

    def __init__(self, base_dir: str = "experiments", seed: int = 42) -> None:
        self.base_dir = os.path.abspath(base_dir)
        self.artifact_mgr = ArtifactManager(base_dir=self.base_dir)
        self.registry = ExperimentRegistry(registry_file=os.path.join(self.base_dir, "experiments.json"))
        self.version_mgr = VersionManager()
        self.repro_mgr = ReproducibilityManager(seed=seed)
        self.current_experiment_id: Optional[str] = None
        self.tracker: Optional[ExperimentTracker] = None

    def create_experiment(
        self,
        name: str = "Aegis_Experiment",
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        description: str = "",
        seed: int = 42,
    ) -> str:
        """
        Creates a new experiment workspace and assigns an ID (e.g. EXP_0001).
        """
        existing_count = len(self.registry.records)
        exp_id = generate_experiment_id(prefix="EXP", index=existing_count + 1)

        # 1. Initialize directory structure
        paths = self.artifact_mgr.initialize_experiment_structure(exp_id)

        # 2. Seed RNGs
        self.repro_mgr.set_seed(seed)

        # 3. Environment Snapshot & Metadata
        EnvironmentSnapshot.export_snapshot(paths["metadata"])
        metadata = MetadataCollector.collect_metadata(experiment_name=name)
        safe_write_json(metadata, os.path.join(paths["metadata"], "experiment_metadata.json"))

        # 4. Register Experiment
        record = ExperimentRecord(
            experiment_id=exp_id,
            name=name,
            date=get_iso_timestamp(),
            model_version=self.version_mgr.get_version("model"),
            status="CREATED",
            tags=tags or ["research"],
            description=description,
            config=config or {},
            artifacts=paths,
            metadata=metadata,
        )
        self.registry.register_experiment(record)

        self.current_experiment_id = exp_id
        self.tracker = ExperimentTracker(metrics_dir=paths["metrics"])

        logger.info(f"[ExperimentManager] Created experiment '{exp_id}' -> '{paths['root']}'")
        return exp_id

    def start_experiment(self, exp_id: str) -> bool:
        """Sets experiment status to RUNNING."""
        self.current_experiment_id = exp_id
        return self.registry.update_experiment_status(exp_id, "RUNNING")

    def finish_experiment(self, exp_id: Optional[str] = None, metrics: Optional[Dict[str, Any]] = None) -> bool:
        """Finalizes experiment, updates metrics summary, and sets status to COMPLETED."""
        target_id = exp_id or self.current_experiment_id
        if not target_id:
            return False

        summary_metrics = metrics or {}
        if self.tracker:
            summary_metrics.update(self.tracker.get_summary_metrics())

        logger.info(f"[ExperimentManager] Finished experiment '{target_id}'")
        return self.registry.update_experiment_status(target_id, "COMPLETED", metrics=summary_metrics)

    def resume_experiment(self, exp_id: str) -> bool:
        """Resumes an existing experiment."""
        rec = self.registry.get_experiment(exp_id)
        if not rec:
            return False

        self.current_experiment_id = exp_id
        metrics_dir = self.artifact_mgr.get_experiment_dir(exp_id) + "/metrics"
        self.tracker = ExperimentTracker(metrics_dir=metrics_dir)

        return self.registry.update_experiment_status(exp_id, "RUNNING")

    def duplicate_experiment(self, source_exp_id: str, new_name: str = "Cloned_Experiment") -> str:
        """Duplicates an existing experiment into a new experiment ID."""
        existing_count = len(self.registry.records)
        new_exp_id = generate_experiment_id(prefix="EXP", index=existing_count + 1)

        self.artifact_mgr.clone_experiment(source_exp_id, new_exp_id)
        src_rec = self.registry.get_experiment(source_exp_id)

        new_rec = ExperimentRecord(
            experiment_id=new_exp_id,
            name=new_name,
            date=get_iso_timestamp(),
            model_version=src_rec.model_version if src_rec else "v1.0.0",
            status="CREATED",
            tags=(src_rec.tags if src_rec else []) + ["duplicate"],
            description=f"Duplicated from {source_exp_id}",
            config=src_rec.config if src_rec else {},
        )
        self.registry.register_experiment(new_rec)
        return new_exp_id

    def archive_experiment(self, exp_id: str) -> str:
        """Archives experiment into a ZIP package file and sets status to ARCHIVED."""
        zip_path = self.artifact_mgr.zip_experiment(exp_id)
        self.registry.update_experiment_status(exp_id, "ARCHIVED")
        return zip_path

    def compare_experiments(self, exp_ids: List[str]) -> Dict[str, Any]:
        """Compares configurations, metrics, and statuses across multiple experiments."""
        comparison = {}
        for eid in exp_ids:
            rec = self.registry.get_experiment(eid)
            if rec:
                comparison[eid] = {
                    "name": rec.name,
                    "status": rec.status,
                    "model_version": rec.model_version,
                    "metrics": rec.metrics,
                    "config": rec.config,
                }
        return comparison
