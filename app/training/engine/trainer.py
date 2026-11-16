"""
Master Trainer Module for Aegis Quantum AI (Task 4.3, Task 4.5, Task 4.6 & Task 5.2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
1. Hybrid Quantum-Classical Training Workflow:
   In Aegis Quantum AI, mini-batches flow from classical PyTorch DataLoaders through classical Transformer layers,
   compressed into low-dimensional latent spaces, rotated via PennyLane VQCs, fused back into classical representations,
   refined via threat attention, and classified. Backpropagation computes gradients across all 8 stages, updating classical
   neural network weights and variational quantum rotation angles (theta) in a single unified backprop step.

2. Training Optimization, Automated Evaluation & Experiment Tracking:
   Prevents over-fitting by monitoring validation loss/accuracy, automatically triggering early stopping,
   maintaining distinct best checkpoints (best_validation_loss.pt, best_accuracy.pt, best_f1.pt), and logging
   multi-channel experiment telemetry (TensorBoard, CSV, JSON, MLflow, Wandb) to export reproducible experiment reports.
"""

import os
import time
from typing import Dict, Any, Optional, Tuple, Callable
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.checkpoint import CheckpointManager
from app.training.config.training_config import TrainingConfig
from app.training.config.experiment_manager import ExperimentManager
from app.training.config.device_manager import DeviceManager
from app.training.config.seed_manager import SeedManager
from app.training.losses.loss_factory import LossFactory
from app.training.engine.optimizer_factory import OptimizerFactory
from app.training.engine.scheduler_factory import SchedulerFactory
from app.training.engine.amp_manager import AMPManager
from app.training.engine.gradient_manager import GradientManager
from app.training.engine.metrics_tracker import MetricsTracker
from app.training.engine.batch_processor import BatchProcessor
from app.training.engine.epoch_runner import EpochRunner
from app.training.engine.training_utils import count_trainable_parameters, move_to_device, estimate_training_time

from app.training.optimization.early_stopping import EarlyStopping
from app.training.optimization.best_model_manager import BestModelManager
from app.training.optimization.training_history import TrainingHistory
from app.training.optimization.performance_monitor import PerformanceMonitor
from app.evaluation.evaluator import AegisEvaluator, EvaluationResults
from app.experiment.experiment_manager import AegisExperimentManager
from app.core.logging import logger


class AegisTrainer:
    """
    Aegis Hybrid Quantum AI Master Training Engine.

    Manages optimizer step execution, learning rate scheduling, mixed precision (AMP),
    gradient clipping, early stopping, best model selection, checkpoint saving, experiment tracking,
    and automated post-training model evaluation.

    Parameters
    ----------
    model : AegisQuantumAI
        Full 8-stage Aegis Quantum AI PyTorch model.
    config : TrainingConfig
        Training configuration object.
    train_loader : DataLoader
        Training PyTorch DataLoader.
    val_loader : Optional[DataLoader], default=None
        Validation PyTorch DataLoader.
    test_loader : Optional[DataLoader], default=None
        Test PyTorch DataLoader.
    experiment_manager : Optional[ExperimentManager], default=None
        Experiment directory provenance manager.
    checkpoint_manager : Optional[CheckpointManager], default=None
        Checkpoint manager instance.
    criterion : Optional[Callable], default=None
        Loss function callable. Defaults to LossFactory.create_loss if None.
    early_stopping : Optional[EarlyStopping], default=None
        Early stopping monitor instance.
    """

    def __init__(
        self,
        model: AegisQuantumAI,
        config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        experiment_manager: Optional[ExperimentManager] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        criterion: Optional[Callable] = None,
        early_stopping: Optional[EarlyStopping] = None,
    ) -> None:
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # 1. Validation & Device Setup
        self._validate_inputs(model, train_loader)
        self.device = DeviceManager.get_torch_device(config.device, config.gpu_id)
        self.model = model.to(self.device)

        # 2. Seed Reproducibility
        SeedManager.set_seed(config.seed, deterministic=True)

        # 3. Factories & Managers
        self.optimizer = OptimizerFactory.create_optimizer(self.model, self.config)
        self.scheduler = SchedulerFactory.create_scheduler(
            self.optimizer, self.config, steps_per_epoch=len(self.train_loader)
        )
        self.criterion = criterion or LossFactory.create_loss(
            self.config, num_classes=self.model.classifier.num_classes
        )
        self.amp_manager = AMPManager(use_amp=config.use_amp, device=self.device)
        self.gradient_manager = GradientManager(max_grad_norm=config.gradient_clip)
        self.metrics_tracker = MetricsTracker(num_classes=self.model.classifier.num_classes)

        self.batch_processor = BatchProcessor(
            model=self.model,
            device=self.device,
            criterion=self.criterion,
            amp_manager=self.amp_manager,
            gradient_manager=self.gradient_manager,
        )
        self.epoch_runner = EpochRunner(
            batch_processor=self.batch_processor,
            metrics_tracker=self.metrics_tracker,
        )

        # 4. Experiment, Checkpoints & Optimization Systems
        self.experiment_manager = experiment_manager or ExperimentManager(
            base_dir="experiments", experiment_name=config.experiment_name
        )
        self.paths = self.experiment_manager.setup_experiment(config)
        self.checkpoint_manager = checkpoint_manager or CheckpointManager()
        self.best_model_manager = BestModelManager(
            checkpoint_dir=self.paths["checkpoints"],
            experiment_id=self.experiment_manager.experiment_id,
        )

        if early_stopping is not None:
            self.early_stopping = early_stopping
        elif getattr(config, "early_stopping_enabled", True):
            self.early_stopping = EarlyStopping(
                patience=getattr(config, "patience", 10),
                monitor=getattr(config, "monitor_metric", "val_loss"),
                mode="min" if "loss" in getattr(config, "monitor_metric", "val_loss") else "max",
            )
        else:
            self.early_stopping = None

        self.performance_monitor = PerformanceMonitor()
        self.training_history = TrainingHistory()
        self.evaluator = AegisEvaluator(device=str(self.device))

        # Experiment Tracking & Logging Framework (Task 5.2)
        self.exp_tracker = AegisExperimentManager(
            base_dir=self.paths.get("experiments", "results/experiments"),
            experiment_name=config.experiment_name,
            use_tensorboard=True,
        )
        self.exp_tracker.log_configuration(self.config)

        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.history: Dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "learning_rate": [],
        }

        logger.info(
            f"[AegisTrainer] Initialized Trainer on device '{self.device}' | "
            f"trainable_params={count_trainable_parameters(self.model):,} | total_epochs={config.epochs}"
        )

    def _validate_inputs(self, model: nn.Module, train_loader: DataLoader) -> None:
        """Validates model and dataloader components before training."""
        if model is None:
            raise ValueError("Model passed to AegisTrainer is None.")
        if train_loader is None or len(train_loader) == 0:
            raise ValueError("train_loader passed to AegisTrainer is empty or None.")

    def train_epoch(self, epoch: int) -> Dict[str, Any]:
        """Runs single training epoch."""
        self.current_epoch = epoch
        metrics = self.epoch_runner.run_train_epoch(self.train_loader, self.optimizer, epoch=epoch)

        current_lr = self.optimizer.param_groups[0]["lr"]
        metrics["learning_rate"] = current_lr

        if self.scheduler is not None and not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step()

        return metrics

    def validate(self, epoch: int) -> Dict[str, Any]:
        """Runs single validation epoch."""
        if self.val_loader is None:
            logger.warning("[AegisTrainer] No val_loader provided. Skipping validation epoch.")
            return {"loss": 0.0, "accuracy": 0.0, "f1_score": 0.0}

        val_metrics = self.epoch_runner.run_val_epoch(self.val_loader, epoch=epoch)

        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(val_metrics["loss"])

        return val_metrics

    def fit(self) -> Dict[str, Any]:
        """Executes complete multi-epoch training lifecycle, loads best checkpoint, and runs evaluation."""
        logger.info(f"=== STARTING AEGIS QUANTUM AI TRAINING LIFECYCLE ({self.config.epochs} EPOCHS) ===")
        start_time = time.time()
        self.exp_tracker.start_run(run_name=f"run_{self.experiment_manager.experiment_id}")

        for epoch in range(1, self.config.epochs + 1):
            self.performance_monitor.start_epoch()

            t_metrics = self.train_epoch(epoch)
            v_metrics = self.validate(epoch)
            perf_metrics = self.performance_monitor.end_epoch(num_samples=len(self.train_loader.dataset))

            # Record history
            self.history["train_loss"].append(t_metrics["loss"])
            self.history["train_acc"].append(t_metrics["accuracy"])
            self.history["val_loss"].append(v_metrics["loss"])
            self.history["val_acc"].append(v_metrics["accuracy"])
            self.history["learning_rate"].append(t_metrics["learning_rate"])

            # Log to Experiment Tracker
            self.exp_tracker.log_training(epoch, t_metrics)
            self.exp_tracker.log_validation(epoch, v_metrics)

            # Combined epoch record for training history export
            epoch_record = {}
            epoch_record.update({f"train_{k}": v for k, v in t_metrics.items()})
            epoch_record.update({f"val_{k}": v for k, v in v_metrics.items()})
            epoch_record.update(perf_metrics)
            self.training_history.record_epoch(epoch, epoch_record)

            # Progress logging
            elapsed = time.time() - start_time
            time_est = estimate_training_time(elapsed, epoch, self.config.epochs)
            logger.info(
                f"Epoch [{epoch:03d}/{self.config.epochs:03d}] | "
                f"Train Loss: {t_metrics['loss']:.4f} | Train Acc: {t_metrics['accuracy']:.4f} | "
                f"Val Loss: {v_metrics['loss']:.4f} | Val Acc: {v_metrics['accuracy']:.4f} | "
                f"LR: {t_metrics['learning_rate']:.6f} | ETA: {time_est['remaining_min']:.1f}m"
            )

            # Best Model Manager updates
            best_updates = self.best_model_manager.update(
                model=self.model,
                epoch=epoch,
                val_loss=v_metrics["loss"],
                val_acc=v_metrics.get("accuracy", 0.0),
                val_f1=v_metrics.get("f1_score", 0.0),
                optimizer=self.optimizer,
            )
            if best_updates["is_best_loss"]:
                self.best_val_loss = v_metrics["loss"]

            # Checkpoint at configured interval
            if self.config.checkpoint_interval > 0 and epoch % self.config.checkpoint_interval == 0:
                self.save_checkpoint(epoch=epoch, val_score=v_metrics["loss"], is_best=False)

            # Early Stopping evaluation
            if self.early_stopping is not None:
                monitor_val = v_metrics["loss"] if "loss" in self.early_stopping.monitor else v_metrics.get("accuracy", 0.0)
                if self.early_stopping.step(monitor_val, model=self.model, epoch=epoch):
                    logger.info(f"[AegisTrainer] Stopping training early at epoch {epoch}.")
                    break

        # Export training history files
        csv_path = os.path.join(self.paths["reports"], "training_history.csv")
        json_path = os.path.join(self.paths["reports"], "training_history.json")
        self.training_history.to_csv(csv_path)
        self.training_history.to_json(json_path)

        total_elapsed = time.time() - start_time
        logger.info(f"=== COMPLETED TRAINING LIFECYCLE in {total_elapsed / 60.0:.2f} minutes ===")

        # AUTOMATED BEST MODEL EVALUATION
        eval_loader = self.test_loader if self.test_loader is not None else self.val_loader
        evaluation_summary: Dict[str, Any] = {}
        evaluation_report_paths: Dict[str, str] = {}

        if eval_loader is not None:
            logger.info("[AegisTrainer] Loading best model checkpoint and executing evaluation suite...")
            self.best_model_manager.load_best_model(self.model, metric="loss", device=str(self.device))
            eval_dir = os.path.join(self.paths["reports"], "evaluation")
            eval_res = self.evaluator.evaluate(self.model, eval_loader, output_dir=eval_dir)
            evaluation_summary = eval_res.metrics
            evaluation_report_paths = eval_res.generated_reports
            self.exp_tracker.log_testing(evaluation_summary)

        fit_res = {
            "history": self.history,
            "best_val_loss": self.best_val_loss,
            "total_epochs": epoch,
            "total_elapsed_sec": round(total_elapsed, 2),
            "stopped_early": self.early_stopping.patience_counter >= self.early_stopping.patience if self.early_stopping else False,
            "evaluation_summary": evaluation_summary,
            "evaluation_report_paths": evaluation_report_paths,
        }

        self.exp_tracker.save_summary(fit_res)
        self.exp_tracker.finish_run()

        return fit_res

    def save_checkpoint(
        self,
        epoch: int,
        val_score: float = 0.0,
        is_best: bool = False,
    ) -> str:
        """Saves current training state checkpoint."""
        extra_meta = {
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "amp_scaler_state_dict": self.amp_manager.scaler.state_dict() if self.amp_manager.scaler is not None else None,
            "experiment_id": self.experiment_manager.experiment_id,
        }

        if is_best:
            ckpt_path = os.path.join(self.paths["checkpoints"], "best_model.pt")
        else:
            ckpt_name = f"checkpoint_epoch_{epoch:04d}.pt"
            ckpt_path = os.path.join(self.paths["checkpoints"], ckpt_name)

        CheckpointManager.save_checkpoint(
            model=self.model,
            save_path=ckpt_path,
            epoch=epoch,
            best_val_score=val_score,
            optimizer_state=self.optimizer.state_dict(),
            extra_metadata=extra_meta,
        )
        return ckpt_path

    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """Loads model weights and extra training state from checkpoint."""
        loaded_model, meta = CheckpointManager.load_checkpoint(
            save_path=checkpoint_path,
            device=str(self.device),
        )

        self.model.load_state_dict(loaded_model.state_dict())

        opt_state = meta.get("optimizer_state_dict")
        if opt_state is not None:
            self.optimizer.load_state_dict(opt_state)

        extra = meta.get("extra_metadata", {})
        if extra:
            if "scheduler_state_dict" in extra and extra["scheduler_state_dict"] is not None and self.scheduler is not None:
                self.scheduler.load_state_dict(extra["scheduler_state_dict"])
            if "amp_scaler_state_dict" in extra and extra["amp_scaler_state_dict"] is not None and self.amp_manager.scaler is not None:
                self.amp_manager.scaler.load_state_dict(extra["amp_scaler_state_dict"])

        self.current_epoch = meta.get("epoch", 0)
        logger.info(f"[AegisTrainer] Loaded checkpoint from '{checkpoint_path}' at epoch {self.current_epoch}.")
        return meta

    def resume_training(self, checkpoint_path: str) -> int:
        """Resumes training from checkpoint."""
        meta = self.load_checkpoint(checkpoint_path)
        return self.current_epoch

    def evaluate(self, dataloader: DataLoader) -> Dict[str, Any]:
        """Evaluates model on given DataLoader."""
        eval_res = self.evaluator.evaluate(self.model, dataloader, output_dir=os.path.join(self.paths["reports"], "evaluation"))
        metrics = eval_res.metrics.copy()
        val_res = self.epoch_runner.run_val_epoch(dataloader, epoch=0)
        metrics["loss"] = val_res.get("loss", 0.0)
        return metrics

    def predict(self, dataloader: DataLoader) -> torch.Tensor:
        """Runs batch inference over DataLoader and returns probability tensor of shape (N, num_classes)."""
        all_probs = []
        for batch in dataloader:
            res = self.batch_processor.process_inference_batch(batch)
            all_probs.append(res["probabilities"].cpu())
        return torch.cat(all_probs, dim=0)
