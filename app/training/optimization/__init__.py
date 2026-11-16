"""
Optimization Package for Aegis Quantum AI (Task 4.5).

Provides EarlyStopping, BestModelManager, GradientAccumulationManager, WarmupScheduler, PerformanceMonitor,
TrainingHistory, and optimization utility functions.
"""

from app.training.optimization.early_stopping import EarlyStopping
from app.training.optimization.best_model_manager import BestModelManager
from app.training.optimization.gradient_accumulation import GradientAccumulationManager
from app.training.optimization.learning_rate_warmup import WarmupScheduler
from app.training.optimization.performance_monitor import PerformanceMonitor
from app.training.optimization.training_history import TrainingHistory
from app.training.optimization.optimization_utils import (
    detect_overfitting,
    moving_average,
    get_memory_usage,
    calculate_training_efficiency,
)

__all__ = [
    "EarlyStopping",
    "BestModelManager",
    "GradientAccumulationManager",
    "WarmupScheduler",
    "PerformanceMonitor",
    "TrainingHistory",
    "detect_overfitting",
    "moving_average",
    "get_memory_usage",
    "calculate_training_efficiency",
]
