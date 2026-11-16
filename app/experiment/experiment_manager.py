"""
Master Experiment Manager Module for Aegis Quantum AI (Task 5.2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Experiment Provenance & Lifecycle Management:
Coordinates experiment creation, directory structure initialization (tensorboard/, checkpoints/, reports/),
logging multi-channel telemetry (TensorBoard, CSV, JSON, MLflow, Wandb), and generating final summary reports.
"""

import os
from typing import Dict, Any, Optional, Union
from app.experiment.experiment_utils import (
    generate_run_id,
    generate_timestamp_str,
    ensure_dir,
    safe_json_serialize,
)
from app.experiment.logger import AegisMasterLogger
from app.experiment.experiment_report import ExperimentReportGenerator
from app.experiment.system_monitor import SystemMonitor
from app.core.logging import logger


class AegisExperimentManager:
    """
    Aegis Master Experiment & Provenance Manager.

    Controls experiment creation, run execution, training/validation telemetry logging,
    XAI output recording, checkpoint destination management, and final report generation.
    """

    def __init__(
        self,
        base_dir: str = "results/experiments",
        experiment_name: str = "Aegis_Quantum_AI",
        use_tensorboard: bool = True,
        use_mlflow: bool = False,
        use_wandb: bool = False,
    ) -> None:
        self.base_dir = ensure_dir(base_dir)
        self.experiment_name = experiment_name
        self.use_tensorboard = use_tensorboard
        self.use_mlflow = use_mlflow
        self.use_wandb = use_wandb

        self.experiment_id = generate_run_id(prefix="EXP")
        self.run_id: Optional[str] = None
        self.exp_dir = os.path.join(self.base_dir, self.experiment_id)

        self.master_logger: Optional[AegisMasterLogger] = None
        self.config_dict: Dict[str, Any] = {}
        self.train_history: Dict[str, Any] = {}
        self.eval_metrics: Dict[str, Any] = {}

    def create_experiment(self, experiment_name: Optional[str] = None, config: Optional[Any] = None) -> str:
        """
        Initializes experiment folder structure and master loggers.

        Parameters
        ----------
        experiment_name : Optional[str], default=None
        config : Optional[Any], default=None

        Returns
        -------
        str
            Experiment ID string.
        """
        if experiment_name:
            self.experiment_name = experiment_name

        self.exp_dir = ensure_dir(os.path.join(self.base_dir, self.experiment_id))
        ensure_dir(os.path.join(self.exp_dir, "checkpoints"))
        ensure_dir(os.path.join(self.exp_dir, "tensorboard"))

        self.master_logger = AegisMasterLogger(
            output_dir=self.exp_dir,
            experiment_name=self.experiment_name,
            use_tensorboard=self.use_tensorboard,
            use_mlflow=self.use_mlflow,
            use_wandb=self.use_wandb,
        )

        if config is not None:
            self.log_configuration(config)

        logger.info(f"[AegisExperimentManager] Created experiment '{self.experiment_id}' at '{self.exp_dir}'.")
        return self.experiment_id

    def start_run(self, run_name: Optional[str] = None) -> str:
        """Starts run lifecycle."""
        if self.master_logger is None:
            self.create_experiment()

        self.run_id = generate_run_id(prefix="RUN")
        if self.master_logger.mlflow_logger is not None:
            self.master_logger.mlflow_logger.start_run(run_name=run_name or self.run_id)

        logger.info(f"[AegisExperimentManager] Started run '{self.run_id}'.")
        return self.run_id

    def log_configuration(self, config: Any) -> None:
        """Logs model & training configuration to JSON and loggers."""
        if hasattr(config, "__dict__"):
            self.config_dict = safe_json_serialize(config.__dict__)
        elif isinstance(config, dict):
            self.config_dict = safe_json_serialize(config)
        else:
            self.config_dict = {"config_str": str(config)}

        if self.master_logger is not None:
            self.master_logger.json_logger.log_experiment_metadata(self.experiment_id, self.config_dict)
            if self.master_logger.mlflow_logger is not None:
                self.master_logger.mlflow_logger.log_params(self.config_dict)

    def log_training(self, epoch: int, train_metrics: Dict[str, Any]) -> None:
        """Logs training epoch metrics."""
        if self.master_logger is not None:
            self.master_logger.csv_logger.log_training_row(epoch, train_metrics)
            if self.master_logger.tb_logger is not None:
                self.master_logger.tb_logger.log_scalars("Train", train_metrics, step=epoch)

    def log_validation(self, epoch: int, val_metrics: Dict[str, Any]) -> None:
        """Logs validation epoch metrics."""
        if self.master_logger is not None:
            self.master_logger.csv_logger.log_validation_row(epoch, val_metrics)
            if self.master_logger.tb_logger is not None:
                self.master_logger.tb_logger.log_scalars("Validation", val_metrics, step=epoch)

    def log_testing(self, test_metrics: Dict[str, Any]) -> None:
        """Logs test evaluation metrics."""
        self.eval_metrics = test_metrics
        if self.master_logger is not None:
            self.master_logger.log_evaluation(test_metrics)

    def log_xai(self, xai_dict: Union[Dict[str, Any], Any]) -> None:
        """Logs XAI output artifacts."""
        if hasattr(xai_dict, "to_dict"):
            data = xai_dict.to_dict()
        else:
            data = xai_dict
        if self.master_logger is not None:
            self.master_logger.log_xai(data)

    def log_explanation_result(self, result: Any) -> None:
        """Logs ExplanationResult object directly."""
        self.log_xai(result)


    def save_summary(self, train_history: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        """Generates and exports final experiment summary reports."""
        if train_history is not None:
            self.train_history = train_history

        hw_info = SystemMonitor.get_hardware_snapshot()
        reports = ExperimentReportGenerator.generate_reports(
            experiment_id=self.experiment_id,
            config_dict=self.config_dict,
            train_history=self.train_history,
            eval_metrics=self.eval_metrics,
            hardware_info=hw_info,
            output_dir=self.exp_dir,
        )

        if self.master_logger is not None:
            self.master_logger.json_logger.log_training_summary(self.train_history)
            self.master_logger.json_logger.log_hardware_info(hw_info)

        return reports

    def finish_run(self) -> None:
        """Finishes run and closes all underlying loggers."""
        self.save_summary()
        if self.master_logger is not None:
            self.master_logger.close()
        logger.info(f"[AegisExperimentManager] Finished experiment run '{self.experiment_id}'.")

    def resume_run(self, run_id: str) -> None:
        """Resumes existing experiment run."""
        self.experiment_id = run_id
        self.exp_dir = os.path.join(self.base_dir, self.experiment_id)
        if not os.path.exists(self.exp_dir):
            os.makedirs(self.exp_dir, exist_ok=True)
        logger.info(f"[AegisExperimentManager] Resumed experiment run '{run_id}'.")
