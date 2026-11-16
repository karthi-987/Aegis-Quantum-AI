"""
Experiment Manager Module for Aegis Quantum AI (Tasks 5.6 + 6.3).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Master Experiment Manager & Reproducibility Lifecycle Orchestrator:
Orchestrates experiment creation, activation, metric logging, checkpointing, artifact archiving,
database indexing, and report generation for Aegis Quantum AI research.
"""

import json
import os
import shutil
from typing import Dict, Any, Optional, List, Union

from app.experiments.experiment_utils import (
    generate_experiment_id,
    ensure_experiment_dir,
    safe_json_serialize,
    get_utc_timestamp,
)
from app.experiments.metadata_collector import MetadataCollector
from app.experiments.config_snapshot import ConfigurationSnapshot
from app.experiments.artifact_manager import ArtifactManager
from app.experiments.experiment_tracker import ExperimentTracker
from app.experiments.reproducibility import ReproducibilityManager
from app.experiments.experiment_database import ExperimentDatabase
from app.experiments.experiment_report import ExperimentReportGenerator
from app.experiments.run_metadata import RunMetadataCollector
from app.experiments.hyperparameter_logger import HyperparameterLogger
from app.experiments.environment_logger import EnvironmentLogger
from app.experiments.seed_manager import ReproducibilitySeedManager
from app.core.logging import logger


class ExperimentManager:
    """
    Master Experiment Manager orchestrating full research experiment lifecycles.

    Supports both Task 6.3 API and Task 5.6 backward-compatible API.

    Parameters
    ----------
    base_dir : str, default='experiments'
        Root directory where experiment folders are created.
    seed : int, default=42
        Global random seed for deterministic reproduction.
    experiment_name : Optional[str], default=None
        Task 5.6 compat: human-readable experiment name.
    """

    def __init__(
        self,
        base_dir: str = "experiments",
        seed: int = 42,
        experiment_name: Optional[str] = None,
    ) -> None:
        self.base_dir = ensure_experiment_dir(base_dir)
        self.seed = seed
        self.experiment_name = experiment_name

        # Seed everything
        self.seed_manager = ReproducibilitySeedManager(seed=seed)
        ReproducibilityManager.seed_everything(seed=seed)

        self.db = ExperimentDatabase(db_path=os.path.join(self.base_dir, "experiment_database.json"))
        # Also expose as .database for Task 6.3 tests
        self.database = self.db

        self.current_exp_id: Optional[str] = None
        self.exp_dir: Optional[str] = None  # Task 5.6 uses .exp_dir
        self.current_exp_dir: Optional[str] = None  # Task 6.3 uses .current_exp_dir
        self.artifact_manager: Optional[ArtifactManager] = None
        self.tracker: Optional[ExperimentTracker] = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.config_snapshot: Optional[ConfigurationSnapshot] = None
        self.report_generator: Optional[ExperimentReportGenerator] = None
        self.status: str = "INIT"

    # ------------------------------------------------------------------
    # Task 6.3 API
    # ------------------------------------------------------------------

    def create_experiment(
        self,
        exp_id: Optional[str] = None,
        model_config: Optional[Any] = None,
        training_config: Optional[Any] = None,
        extra_configs: Optional[Dict[str, Any]] = None,
        # Task 5.6 compat kwargs
        hparams: Optional[Dict[str, Any]] = None,
        configs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Creates a new experiment directory with standard subdirectories.

        Supports both Task 6.3 kwargs (model_config, training_config) and
        Task 5.6 kwargs (hparams, configs).

        Returns
        -------
        str
            The created experiment ID.
        """
        if exp_id is None:
            exp_id = generate_experiment_id(prefix="EXP")

        self.current_exp_id = exp_id
        exp_path = os.path.join(self.base_dir, exp_id)
        os.makedirs(exp_path, exist_ok=True)
        self.exp_dir = exp_path
        self.current_exp_dir = exp_path
        self.status = "RUNNING"

        # Components
        self.artifact_manager = ArtifactManager(exp_path)
        self.tracker = ExperimentTracker(metrics_dir=os.path.join(exp_path, "metrics"),
                                         output_dir=exp_path)
        self.report_generator = ExperimentReportGenerator(exp_path)

        # Collect & persist metadata
        self.metadata = MetadataCollector.collect_metadata({"seed": self.seed})
        meta_path = os.path.join(exp_path, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

        # Task 5.6 environment & hyperparameter logging
        EnvironmentLogger.capture_environment(output_dir=exp_path)
        if hparams:
            hp_logger = HyperparameterLogger(output_dir=exp_path)
            hp_logger.log_hyperparameters(hparams)

        # Config snapshot (Task 6.3 style)
        if model_config or training_config or extra_configs:
            self.config_snapshot = ConfigurationSnapshot.from_configs(
                model_config=model_config,
                training_config=training_config,
                extra_configs=extra_configs,
            )
            self.config_snapshot.save(os.path.join(exp_path, "config"))

        # Config snapshot (Task 5.6 style)
        if configs:
            ConfigurationSnapshot.save_snapshot(output_dir=exp_path, **{
                k: v for k, v in configs.items()
            })

        logger.info(f"[ExperimentManager] Created experiment '{exp_id}' -> '{exp_path}'")
        return exp_id

    def start_experiment(self) -> None:
        """Starts experiment tracking session."""
        if not self.current_exp_id:
            raise RuntimeError("No active experiment. Call create_experiment() first.")
        self.status = "RUNNING"
        logger.info(f"[ExperimentManager] Started execution of experiment '{self.current_exp_id}'.")

    def end_experiment(self) -> Dict[str, Any]:
        """
        Task 6.3 API: finalizes experiment, generates reports, updates database.
        """
        if not self.current_exp_id or not self.current_exp_dir:
            raise RuntimeError("No active experiment to end.")

        summary_metrics = self.tracker.get_summary() if self.tracker else {}
        config_dict = self.config_snapshot.config_dict if self.config_snapshot else {}
        self.status = "COMPLETED"

        # Save Reports
        if self.report_generator and self.metadata:
            self.report_generator.generate_report(
                exp_id=self.current_exp_id,
                metadata=self.metadata,
                config=config_dict,
                summary_metrics=summary_metrics,
            )

        # Register in Database
        if self.metadata:
            self.db.register_experiment(
                exp_id=self.current_exp_id,
                metadata=self.metadata,
                summary_metrics=summary_metrics,
                config=config_dict,
                exp_dir=self.current_exp_dir,
            )

        logger.info(f"[ExperimentManager] Finalized experiment '{self.current_exp_id}'.")
        return {
            "exp_id": self.current_exp_id,
            "exp_dir": self.current_exp_dir,
            "summary_metrics": summary_metrics,
            "status": self.status,
        }

    def archive_experiment(self, exp_id: Optional[str] = None) -> str:
        """Compresses experiment directory into ZIP file."""
        target_id = exp_id or self.current_exp_id
        if not target_id:
            raise ValueError("No experiment ID provided to archive.")
        exp_path = os.path.join(self.base_dir, target_id)
        mgr = ArtifactManager(exp_path)
        return mgr.compress_experiment()

    def delete_experiment(self, exp_id: str) -> bool:
        """Deletes an experiment directory and removes from database index."""
        exp_path = os.path.join(self.base_dir, exp_id)
        if os.path.exists(exp_path):
            shutil.rmtree(exp_path)
            self.db.records = [r for r in self.db.records if r.get("exp_id") != exp_id and r.get("experiment_id") != exp_id]
            self.db._records_dict.pop(exp_id, None)
            self.db._save()
            logger.info(f"[ExperimentManager] Deleted experiment '{exp_id}'.")
            return True
        return False

    def clone_experiment(self, source_exp_id: str, new_exp_id: Optional[str] = None) -> str:
        """Clones configuration of an existing experiment to launch a new run."""
        source_dir = os.path.join(self.base_dir, source_exp_id)

        config_path = os.path.join(source_dir, "config", "config_snapshot.json")
        if os.path.exists(config_path):
            snapshot = ConfigurationSnapshot.load(config_path)
            configs = snapshot.config_dict
        else:
            source_rec = self.db.search_by_id(source_exp_id)
            if source_rec:
                configs = source_rec.get("config", {})
            else:
                raise FileNotFoundError(f"Source experiment '{source_exp_id}' configuration not found.")

        new_id = self.create_experiment(
            exp_id=new_exp_id,
            model_config=configs.get("model_config"),
            training_config=configs.get("training_config"),
        )
        logger.info(f"[ExperimentManager] Cloned experiment '{source_exp_id}' -> '{new_id}'.")
        return new_id

    # ------------------------------------------------------------------
    # Task 5.6 backward-compatible API
    # ------------------------------------------------------------------

    def finish_experiment(
        self,
        eval_metrics: Optional[Dict[str, Any]] = None,
        status: str = "COMPLETED",
    ) -> Dict[str, Any]:
        """
        Task 5.6 API: finalizes experiment with eval_metrics and status.

        Parameters
        ----------
        eval_metrics : Optional[Dict[str, Any]]
        status : str

        Returns
        -------
        Dict[str, Any]
        """
        self.status = status

        summary = {
            "experiment_id": self.current_exp_id,
            "exp_dir": self.exp_dir,
            "status": status,
            "evaluation_metrics": eval_metrics or {},
        }

        # Add to DB
        self.db.add_experiment(summary)

        logger.info(f"[ExperimentManager] Finished experiment '{self.current_exp_id}' -> status={status}")
        return summary
