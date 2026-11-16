"""
Training Engine Package for Aegis Quantum AI (Task 4.3).

Provides AegisTrainer, EpochRunner, BatchProcessor, OptimizerFactory, SchedulerFactory, AMPManager, GradientManager, and MetricsTracker.
"""

from app.training.engine.trainer import AegisTrainer
from app.training.engine.epoch_runner import EpochRunner
from app.training.engine.batch_processor import BatchProcessor
from app.training.engine.optimizer_factory import OptimizerFactory
from app.training.engine.scheduler_factory import SchedulerFactory
from app.training.engine.amp_manager import AMPManager
from app.training.engine.gradient_manager import GradientManager
from app.training.engine.metrics_tracker import MetricsTracker
from app.training.engine.training_utils import (
    set_training_mode,
    set_eval_mode,
    move_to_device,
    count_trainable_parameters,
    clear_gpu_cache,
    seed_everything,
    estimate_training_time,
)

__all__ = [
    "AegisTrainer",
    "EpochRunner",
    "BatchProcessor",
    "OptimizerFactory",
    "SchedulerFactory",
    "AMPManager",
    "GradientManager",
    "MetricsTracker",
    "set_training_mode",
    "set_eval_mode",
    "move_to_device",
    "count_trainable_parameters",
    "clear_gpu_cache",
    "seed_everything",
    "estimate_training_time",
]
