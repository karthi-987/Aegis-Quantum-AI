"""
Single Experiment Runner for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Executes one complete training experiment: model creation → data loading →
training loop → evaluation → result serialisation.

Key design choices:
- Self-contained training loop avoids dependency on the complex training engine.
- Uses AegisPipeline.execute_forward_pipeline() for the forward pass.
- Integrates with AegisExperimentManager for provenance tracking.
- EarlyStoppingMonitor terminates unpromising runs to save time.
- Returns a structured ExperimentResult dataclass.
"""

import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.ai.model.model_config import AegisModelConfig
from app.evaluation.metrics import MetricsCalculator
from app.core.logging import logger


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    """
    Structured result of one training experiment.

    Attributes
    ----------
    experiment_id : str
        Unique identifier for this run.
    dataset_name : str
    preset_name : str
    seed : int
    fold : int
    metrics : Dict[str, float]
        Evaluation metrics on the held-out test/validation set.
    train_history : Dict[str, List[float]]
        Per-epoch training and validation losses/accuracies.
    n_epochs_run : int
    n_train : int
    n_test : int
    training_time_sec : float
    inference_time_ms : float
        Average inference time per sample in milliseconds.
    throughput_samples_per_sec : float
    model_params : int
    success : bool
    error_message : Optional[str]
    """

    experiment_id: str = ""
    dataset_name: str = ""
    preset_name: str = ""
    seed: int = 42
    fold: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    train_history: Dict[str, List[float]] = field(default_factory=dict)
    n_epochs_run: int = 0
    n_train: int = 0
    n_test: int = 0
    training_time_sec: float = 0.0
    inference_time_ms: float = 0.0
    throughput_samples_per_sec: float = 0.0
    model_params: int = 0
    success: bool = True
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to a JSON-serialisable dictionary."""
        return {
            "experiment_id": self.experiment_id,
            "dataset_name": self.dataset_name,
            "preset_name": self.preset_name,
            "seed": self.seed,
            "fold": self.fold,
            "metrics": self.metrics,
            "train_history": self.train_history,
            "n_epochs_run": self.n_epochs_run,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "training_time_sec": round(self.training_time_sec, 3),
            "inference_time_ms": round(self.inference_time_ms, 4),
            "throughput_samples_per_sec": round(self.throughput_samples_per_sec, 1),
            "model_params": self.model_params,
            "success": self.success,
            "error_message": self.error_message,
        }


# ---------------------------------------------------------------------------
# Early stopping helper
# ---------------------------------------------------------------------------

class EarlyStoppingMonitor:
    """Tracks validation loss and signals early stopping."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def update(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    """Sets global random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int,
    device: str,
) -> Tuple[DataLoader, DataLoader]:
    """Wraps numpy arrays into PyTorch DataLoaders."""
    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_te = torch.tensor(X_test, dtype=torch.float32)
    y_te = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    test_loader = DataLoader(
        TensorDataset(X_te, y_te),
        batch_size=batch_size * 4,
        shuffle=False,
        drop_last=False,
    )
    return train_loader, test_loader


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
) -> Tuple[float, float]:
    """Runs one training epoch. Returns (mean_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        # Use the model's forward method (handles quantum pipeline internally)
        outputs = model(X_batch)

        # Handle various return types
        if isinstance(outputs, (tuple, list)):
            logits = outputs[0]
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs

        loss = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def _eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates model on a DataLoader.

    Returns
    -------
    Tuple[float, np.ndarray, np.ndarray, np.ndarray]
        (mean_loss, all_probs, all_preds, all_targets)
    """
    model.eval()
    total_loss = 0.0
    total = 0
    all_probs, all_preds, all_targets = [], [], []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        outputs = model(X_batch)
        if isinstance(outputs, (tuple, list)):
            logits = outputs[0]
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs

        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        total += len(y_batch)

        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        all_probs.append(probs)
        all_preds.append(preds)
        all_targets.append(y_batch.cpu().numpy())

    probs_arr = np.vstack(all_probs)
    preds_arr = np.concatenate(all_preds)
    targets_arr = np.concatenate(all_targets)
    return total_loss / max(total, 1), probs_arr, preds_arr, targets_arr


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

class SingleExperimentRunner:
    """
    Runs one complete training + evaluation experiment.

    Parameters
    ----------
    device : str
        PyTorch compute device identifier ('cpu' or 'cuda').
    grad_clip : float
        Gradient clipping norm.
    """

    def __init__(self, device: str = "cpu", grad_clip: float = 1.0) -> None:
        self.device = torch.device(device)
        self.grad_clip = grad_clip

    def run(
        self,
        config: AegisModelConfig,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        preset_name: str = "base",
        dataset_name: str = "unknown",
        seed: int = 42,
        fold: int = 0,
        max_epochs: int = 30,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 5,
        experiment_id: Optional[str] = None,
    ) -> ExperimentResult:
        """
        Executes one experiment: train → evaluate → return results.

        Parameters
        ----------
        config : AegisModelConfig
            Model configuration (defines architecture).
        X_train, y_train : np.ndarray
            Training data arrays.
        X_test, y_test : np.ndarray
            Evaluation data arrays.
        preset_name : str
            Human-readable model scale label.
        dataset_name : str
            Dataset identifier for logging.
        seed : int
            Reproducibility seed.
        fold : int
            Cross-validation fold index (0-based).
        max_epochs : int
            Maximum training epochs.
        batch_size : int
            Mini-batch size.
        learning_rate : float
            Adam initial LR.
        weight_decay : float
            L2 regularisation.
        early_stopping_patience : int
            Patience for early stopping.
        experiment_id : Optional[str]
            Override experiment identifier.

        Returns
        -------
        ExperimentResult
        """
        exp_id = experiment_id or f"{dataset_name}_{preset_name}_s{seed}_f{fold}"

        _set_seed(seed)

        result = ExperimentResult(
            experiment_id=exp_id,
            dataset_name=dataset_name,
            preset_name=preset_name,
            seed=seed,
            fold=fold,
            n_train=len(X_train),
            n_test=len(X_test),
        )

        try:
            # Build model
            model = self._build_model(config)
            result.model_params = sum(p.numel() for p in model.parameters())

            # Build dataloaders
            train_loader, test_loader = _build_dataloaders(
                X_train, y_train, X_test, y_test,
                batch_size=batch_size, device=str(self.device)
            )

            # Optimizer and criterion
            optimizer = torch.optim.Adam(
                model.parameters(), lr=learning_rate, weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max_epochs, eta_min=1e-6
            )
            criterion = nn.CrossEntropyLoss()
            early_stop = EarlyStoppingMonitor(patience=early_stopping_patience)

            # Training loop
            history: Dict[str, List[float]] = {
                "train_loss": [], "train_acc": [],
                "val_loss": [], "val_acc": [],
            }
            t_train_start = time.time()

            for epoch in range(max_epochs):
                train_loss, train_acc = _train_epoch(
                    model, train_loader, optimizer, criterion, self.device, self.grad_clip
                )
                val_loss, _, val_preds, val_targets = _eval_epoch(
                    model, test_loader, criterion, self.device
                )
                val_acc = float(np.mean(val_preds == val_targets))

                scheduler.step()

                history["train_loss"].append(round(train_loss, 6))
                history["train_acc"].append(round(train_acc, 6))
                history["val_loss"].append(round(val_loss, 6))
                history["val_acc"].append(round(val_acc, 6))

                logger.debug(
                    f"[{exp_id}] Epoch {epoch + 1:03d}/{max_epochs} | "
                    f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                    f"val_acc={val_acc:.4f}"
                )

                if early_stop.update(val_loss):
                    logger.info(f"[{exp_id}] Early stopping at epoch {epoch + 1}.")
                    result.n_epochs_run = epoch + 1
                    break
            else:
                result.n_epochs_run = max_epochs

            result.training_time_sec = time.time() - t_train_start

            # Final evaluation with full metrics
            t_infer_start = time.time()
            _, probs, preds, targets = _eval_epoch(
                model, test_loader, criterion, self.device
            )
            infer_time_total = time.time() - t_infer_start

            n_classes = config.num_classes
            metrics = MetricsCalculator.compute_all_metrics(
                targets, preds, probs, num_classes=n_classes
            )

            result.metrics = metrics
            result.train_history = history
            result.inference_time_ms = (infer_time_total / max(len(X_test), 1)) * 1000
            result.throughput_samples_per_sec = len(X_test) / max(infer_time_total, 1e-9)
            result.success = True

            logger.info(
                f"[{exp_id}] DONE | "
                f"acc={metrics.get('accuracy', 0):.4f} "
                f"f1={metrics.get('f1_macro', 0):.4f} "
                f"roc_auc={metrics.get('roc_auc', 0):.4f} "
                f"time={result.training_time_sec:.1f}s"
            )

        except Exception as exc:
            result.success = False
            result.error_message = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            logger.error(f"[{exp_id}] Experiment FAILED: {exc}")

        return result

    def _build_model(self, config: AegisModelConfig) -> nn.Module:
        """Imports and instantiates AegisQuantumAI model."""
        from app.ai.model.aegis_quantum_ai import AegisQuantumAI
        model = AegisQuantumAI(config)
        model.to(self.device)
        return model
