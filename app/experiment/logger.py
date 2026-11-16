"""
Master Logger Module for Aegis Quantum AI (Task 5.2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Master Telemetry Logger for Aegis Quantum AI:
Aggregates TensorBoardLogger, CSVLogger, JSONLogger, MLflowLogger, WandbLogger, and SystemMonitor.
Records epoch loss, accuracy, F1, learning rate, memory footprint, and hardware metrics across all active channels.
"""

import os
from typing import Dict, Any, Optional
from app.experiment.experiment_utils import ensure_dir
from app.experiment.tensorboard_logger import TensorBoardLogger
from app.experiment.csv_logger import CSVLogger
from app.experiment.json_logger import JSONLogger
from app.experiment.mlflow_logger import MLflowLogger
from app.experiment.wandb_logger import WandbLogger
from app.experiment.system_monitor import SystemMonitor
from app.core.logging import logger


class AegisMasterLogger:
    """
    Aegis Master Telemetry & Experiment Logger.

    Coordinates multi-backend logging across TensorBoard, CSV, JSON, MLflow, and Wandb.
    """

    def __init__(
        self,
        output_dir: str = "results/experiments",
        experiment_name: str = "Aegis_Quantum_AI",
        use_tensorboard: bool = True,
        use_mlflow: bool = False,
        use_wandb: bool = False,
    ) -> None:
        self.output_dir = ensure_dir(output_dir)

        tb_dir = os.path.join(self.output_dir, "tensorboard")
        self.tb_logger = TensorBoardLogger(log_dir=tb_dir) if use_tensorboard else None
        self.csv_logger = CSVLogger(output_dir=self.output_dir)
        self.json_logger = JSONLogger(output_dir=self.output_dir)

        self.mlflow_logger = MLflowLogger(experiment_name=experiment_name) if use_mlflow else None
        self.wandb_logger = WandbLogger(project=experiment_name) if use_wandb else None
        self.system_monitor = SystemMonitor()

    def log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, Any],
        val_metrics: Dict[str, Any],
        learning_rate: float,
    ) -> None:
        """
        Logs complete epoch training and validation metrics.

        Parameters
        ----------
        epoch : int
        train_metrics : Dict[str, Any]
        val_metrics : Dict[str, Any]
        learning_rate : float
        """
        # CSV Logging
        self.csv_logger.log_training_row(epoch, train_metrics)
        self.csv_logger.log_validation_row(epoch, val_metrics)

        # TensorBoard Logging
        if self.tb_logger is not None:
            self.tb_logger.log_scalars("Train", train_metrics, step=epoch)
            self.tb_logger.log_scalars("Validation", val_metrics, step=epoch)
            self.tb_logger.log_scalar("LearningRate", learning_rate, step=epoch)

        # MLflow & Wandb Logging
        if self.mlflow_logger is not None:
            ml_metrics = {f"train_{k}": float(v) for k, v in train_metrics.items() if isinstance(v, (int, float))}
            ml_metrics.update({f"val_{k}": float(v) for k, v in val_metrics.items() if isinstance(v, (int, float))})
            ml_metrics["learning_rate"] = learning_rate
            self.mlflow_logger.log_metrics(ml_metrics, step=epoch)

        if self.wandb_logger is not None:
            wb_metrics = {f"train_{k}": v for k, v in train_metrics.items()}
            wb_metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
            wb_metrics["learning_rate"] = learning_rate
            self.wandb_logger.log_metrics(wb_metrics, step=epoch)

    def log_evaluation(self, eval_metrics: Dict[str, Any]) -> None:
        """Logs post-training test evaluation metrics."""
        self.csv_logger.log_test_row(eval_metrics)
        self.json_logger.log_evaluation_results(eval_metrics)

        if self.tb_logger is not None:
            self.tb_logger.log_scalars("Test_Evaluation", eval_metrics, step=0)

    def log_xai(self, xai_results: Dict[str, Any]) -> None:
        """Logs XAI summary metrics and artifact plots."""
        if self.tb_logger is not None:
            reports = xai_results.get("generated_reports", {})
            for tag, img_path in reports.items():
                if isinstance(img_path, str) and img_path.endswith(".png"):
                    self.tb_logger.log_image(f"XAI/{tag}", img_path, step=0)

    def close(self) -> None:
        """Flushes and closes all underlying loggers."""
        if self.tb_logger is not None:
            self.tb_logger.close()
        if self.mlflow_logger is not None:
            self.mlflow_logger.end_run()
        if self.wandb_logger is not None:
            self.wandb_logger.finish()

        # Save hardware report snapshot
        hw_path = os.path.join(self.output_dir, "hardware.json")
        self.system_monitor.save_hardware_report(hw_path)
