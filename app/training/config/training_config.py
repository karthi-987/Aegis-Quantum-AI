"""
Training Configuration Module for Aegis Quantum AI (Task 4.1).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
1. Why Centralized Configuration Simplifies Large Research Projects:
   A single, validated configuration dataclass decouples model training logic from hardcoded hyperparameter values,
   preventing accidental parameter drift and enabling seamless grid search or automated hyperparameter tuning pipelines.

2. Why Reproducibility is Critical in AI Research:
   In AI research, non-deterministic initializations or unrecorded hardware configurations make empirical findings irreproducible.
   Centralized configuration validation guarantees that any research laboratory can inspect exact training hyperparameters.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import os
from typing import Dict, Any, List, Optional


@dataclass
class TrainingConfig:
    """
    Centralized Training Configuration.

    Dataset Settings
    ----------------
    dataset_path : str, default=''
        Path to input CSV or Parquet dataset file.
    train_split : float, default=0.7
        Training set split ratio.
    validation_split : float, default=0.15
        Validation set split ratio.
    test_split : float, default=0.15
        Test set split ratio.
    batch_size : int, default=32
        Training batch size.
    shuffle : bool, default=True
        Whether to shuffle training batches.
    num_workers : int, default=0
        DataLoader background worker processes.

    Training Settings
    -----------------
    epochs : int, default=50
        Total training epochs.
    learning_rate : float, default=0.001
        Initial learning rate.
    weight_decay : float, default=1e-4
        L2 regularization weight decay factor.
    optimizer : str, default='adamw'
        Optimizer algorithm ('adam', 'adamw', 'sgd', 'rmsprop').
    scheduler : str, default='cosine'
        Learning rate scheduler ('cosine', 'step', 'reduce_on_plateau', 'none').
    gradient_clip : float, default=1.0
        Maximum norm for gradient clipping.

    Loss & Precision
    ----------------
    loss_function : str, default='cross_entropy'
        Loss function identifier ('cross_entropy', 'bce', 'focal_loss', 'nll_loss').
    label_smoothing : float, default=0.0
        Label smoothing factor in [0.0, 0.2].
    class_weights : Optional[List[float]], default=None
        Optional list of class penalty weights.
    use_amp : bool, default=False
        Whether to use Automatic Mixed Precision (AMP).

    Checkpointing & Logging
    -----------------------
    save_best : bool, default=True
        Save checkpoint with best validation metric.
    save_last : bool, default=True
        Save checkpoint at final epoch.
    checkpoint_interval : int, default=5
        Epoch interval for saving intermediate checkpoints.
    log_interval : int, default=10
        Step interval for logging metrics.
    tensorboard : bool, default=True
        Enable TensorBoard event logging.
    csv_logging : bool, default=True
        Enable CSV metric logging.

    Early Stopping & Hardware
    -------------------------
    early_stopping_enabled : bool, default=True
        Enable early stopping monitoring.
    patience : int, default=10
        Early stopping patience in epochs.
    monitor_metric : str, default='val_loss'
        Target metric to monitor for early stopping and best checkpoint.
    device : str, default='auto'
        Target device ('auto', 'cpu', 'cuda', 'cuda:0').
    gpu_id : int, default=0
        GPU index if using CUDA.
    use_cuda : bool, default=True
        Allow CUDA GPU execution if available.
    seed : int, default=42
        Random seed for experiment reproducibility.

    Metadata
    --------
    experiment_name : str, default='threat_detection_exp'
    version : str, default='v1.0'
    author : str, default='Aegis AI Research'
    description : str, default='Default hybrid quantum-classical training experiment'
    timestamp : str, default=''
    config_version : str, default='1.0'
    """

    # Dataset Settings
    dataset_path: str = ""
    train_split: float = 0.7
    validation_split: float = 0.15
    test_split: float = 0.15
    batch_size: int = 32
    shuffle: bool = True
    num_workers: int = 0

    # Training Settings
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    gradient_clip: float = 1.0

    # Loss Settings
    loss_function: str = "cross_entropy"
    label_smoothing: float = 0.0
    focal_gamma: float = 2.0
    class_weights: Optional[List[float]] = None
    use_amp: bool = False

    # Checkpoint
    save_best: bool = True
    save_last: bool = True
    checkpoint_interval: int = 5

    # Logging
    log_interval: int = 10
    tensorboard: bool = True
    csv_logging: bool = True

    # Early Stopping
    early_stopping_enabled: bool = True
    patience: int = 10
    monitor_metric: str = "val_loss"

    # Hardware & Seed
    device: str = "auto"
    gpu_id: int = 0
    use_cuda: bool = True
    seed: int = 42

    # Metadata
    experiment_name: str = "threat_detection_experiment"
    version: str = "v1.0"
    author: str = "Aegis AI Research"
    description: str = "Default hybrid quantum-classical training experiment"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config_version: str = "1.0"

    ALLOWED_OPTIMIZERS = {"adam", "adamw", "sgd", "rmsprop"}
    ALLOWED_SCHEDULERS = {"cosine", "step", "reduce_on_plateau", "onecycle", "exponential", "none"}
    ALLOWED_LOSSES = {"cross_entropy", "bce", "focal_loss", "label_smoothing", "hybrid", "nll_loss"}

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """
        Validates configuration consistency and numerical constraints.

        Raises
        ------
        ValueError
            If configuration constraints are violated.
        """
        if self.epochs <= 0:
            raise ValueError(f"epochs must be a positive integer, got {self.epochs}.")

        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be greater than 0, got {self.learning_rate}.")

        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size}.")

        if self.checkpoint_interval <= 0:
            raise ValueError(f"checkpoint_interval must be a positive integer, got {self.checkpoint_interval}.")

        if self.patience <= 0:
            raise ValueError(f"patience must be a positive integer, got {self.patience}.")

        # Split ratios sum validation
        split_sum = self.train_split + self.validation_split + self.test_split
        if abs(split_sum - 1.0) > 1e-4:
            raise ValueError(
                f"Split ratios (train={self.train_split}, val={self.validation_split}, test={self.test_split}) "
                f"must sum to 1.0, got {round(split_sum, 4)}."
            )

        opt_clean = self.optimizer.strip().lower()
        if opt_clean not in self.ALLOWED_OPTIMIZERS:
            raise ValueError(
                f"Unsupported optimizer '{self.optimizer}'. Allowed: {sorted(list(self.ALLOWED_OPTIMIZERS))}."
            )

        sched_clean = self.scheduler.strip().lower()
        if sched_clean not in self.ALLOWED_SCHEDULERS:
            raise ValueError(
                f"Unsupported scheduler '{self.scheduler}'. Allowed: {sorted(list(self.ALLOWED_SCHEDULERS))}."
            )

        loss_clean = self.loss_function.strip().lower()
        if loss_clean not in self.ALLOWED_LOSSES:
            raise ValueError(
                f"Unsupported loss_function '{self.loss_function}'. Allowed: {sorted(list(self.ALLOWED_LOSSES))}."
            )

    def summary(self) -> str:
        """
        Generates a professional ASCII report summarizing the training configuration.

        Returns
        -------
        str
            Formatted ASCII report string.
        """
        lines = [
            "=" * 50,
            " AEGIS QUANTUM AI TRAINING CONFIG",
            "=" * 50,
            f"Experiment Name   : {self.experiment_name}",
            f"Author            : {self.author}",
            f"Dataset Path      : {self.dataset_path or 'Not Specified'}",
            f"Train Split       : {self.train_split * 100:.1f}%",
            f"Validation Split  : {self.validation_split * 100:.1f}%",
            f"Test Split        : {self.test_split * 100:.1f}%",
            "-" * 50,
            f"Epochs            : {self.epochs}",
            f"Batch Size        : {self.batch_size}",
            f"Learning Rate     : {self.learning_rate}",
            f"Weight Decay      : {self.weight_decay}",
            f"Optimizer         : {self.optimizer.upper()}",
            f"Scheduler         : {self.scheduler.capitalize()}",
            f"Loss Function     : {self.loss_function}",
            f"AMP (Mixed Prec.) : {'Enabled' if self.use_amp else 'Disabled'}",
            "-" * 50,
            f"Early Stopping    : {'Enabled (patience=' + str(self.patience) + ')' if self.early_stopping_enabled else 'Disabled'}",
            f"Checkpointing     : Save Best={self.save_best}, Interval={self.checkpoint_interval} eps",
            f"TensorBoard       : {'Enabled' if self.tensorboard else 'Disabled'}",
            f"Target Device     : {self.device} (GPU ID: {self.gpu_id})",
            f"Random Seed       : {self.seed}",
            "=" * 50,
        ]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Converts configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainingConfig":
        """Creates configuration from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)
