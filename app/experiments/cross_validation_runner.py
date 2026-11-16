"""
Stratified K-Fold Cross-Validation Runner for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Executes stratified K-fold cross-validation across multiple random seeds,
aggregating per-fold metrics into mean ± standard deviation for publication-quality
reporting. Follows the IEEE standard experimental protocol for IDS evaluation.

Each seed generates an independent fold split, providing 5 × 5 = 25 independent
measurement pairs for rigorous statistical validation.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.model_selection import StratifiedKFold

from app.ai.model.model_config import AegisModelConfig
from app.experiments.experiment_runner import ExperimentResult, SingleExperimentRunner
from app.experiments.dataset_loader import CybersecurityDatasetLoader
from app.core.logging import logger


# ---------------------------------------------------------------------------
# CV Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CVResult:
    """
    Aggregated cross-validation result for one (dataset, preset, seed) triple.

    Attributes
    ----------
    dataset_name, preset_name, seed : identification fields
    n_folds : int
    fold_results : List[ExperimentResult]
        Individual per-fold results.
    mean_metrics : Dict[str, float]
        Mean metric values across folds.
    std_metrics : Dict[str, float]
        Standard deviation of metric values across folds.
    total_time_sec : float
    n_successful_folds : int
    """

    dataset_name: str = ""
    preset_name: str = ""
    seed: int = 42
    n_folds: int = 5
    fold_results: List[ExperimentResult] = field(default_factory=list)
    mean_metrics: Dict[str, float] = field(default_factory=dict)
    std_metrics: Dict[str, float] = field(default_factory=dict)
    total_time_sec: float = 0.0
    n_successful_folds: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "preset_name": self.preset_name,
            "seed": self.seed,
            "n_folds": self.n_folds,
            "n_successful_folds": self.n_successful_folds,
            "mean_metrics": self.mean_metrics,
            "std_metrics": self.std_metrics,
            "total_time_sec": round(self.total_time_sec, 2),
            "fold_results": [f.to_dict() for f in self.fold_results],
        }

    @property
    def mean_f1(self) -> float:
        return self.mean_metrics.get("f1_macro", 0.0)

    @property
    def mean_accuracy(self) -> float:
        return self.mean_metrics.get("accuracy", 0.0)

    @property
    def mean_roc_auc(self) -> float:
        return self.mean_metrics.get("roc_auc", 0.0)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class StratifiedKFoldRunner:
    """
    Stratified K-Fold Cross-Validation Runner.

    Runs ``n_folds`` cross-validation for a single (dataset, preset, seed) triple.
    Each fold uses fold-specific train/validation scaling to avoid data leakage.

    Parameters
    ----------
    dataset_loader : CybersecurityDatasetLoader
        Loader instance for dataset access.
    experiment_runner : SingleExperimentRunner
        Underlying experiment runner.
    n_folds : int
        Number of stratified folds.
    """

    def __init__(
        self,
        dataset_loader: Optional[CybersecurityDatasetLoader] = None,
        experiment_runner: Optional[SingleExperimentRunner] = None,
        n_folds: int = 5,
    ) -> None:
        self.dataset_loader = dataset_loader or CybersecurityDatasetLoader()
        self.experiment_runner = experiment_runner or SingleExperimentRunner()
        self.n_folds = n_folds

    def run(
        self,
        config: AegisModelConfig,
        dataset_name: str,
        preset_name: str,
        seed: int,
        n_samples: Optional[int] = None,
        max_epochs: int = 30,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 5,
    ) -> CVResult:
        """
        Executes stratified K-fold CV for one (dataset, preset, seed) triple.

        Parameters
        ----------
        config : AegisModelConfig
            Model configuration.
        dataset_name : str
            Benchmark dataset name.
        preset_name : str
            Human-readable model size label.
        seed : int
            Random seed for fold splits and model initialisation.
        n_samples : Optional[int]
            Sample count cap (fast-mode).
        max_epochs : int
            Max training epochs per fold.
        batch_size : int
            Mini-batch size.
        learning_rate : float
            Adam LR.
        weight_decay : float
            L2 regularisation.
        early_stopping_patience : int
            Early stopping patience.

        Returns
        -------
        CVResult
        """
        t_start = time.time()
        cv_result = CVResult(
            dataset_name=dataset_name,
            preset_name=preset_name,
            seed=seed,
            n_folds=self.n_folds,
        )

        logger.info(
            f"[CV] Starting {self.n_folds}-fold CV | "
            f"dataset={dataset_name} preset={preset_name} seed={seed}"
        )

        # Load full unscaled dataset
        X_raw, y_raw, source = self.dataset_loader.load_unscaled(
            dataset_name, n_samples=n_samples, random_state=seed
        )
        logger.info(
            f"[CV] Dataset loaded: {len(X_raw)} samples, "
            f"source={source}, shape={X_raw.shape}"
        )

        # Stratified K-Fold split
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=seed)
        fold_results: List[ExperimentResult] = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_raw, y_raw)):
            logger.info(
                f"[CV] Fold {fold_idx + 1}/{self.n_folds} | "
                f"train={len(train_idx)} val={len(val_idx)}"
            )

            # Per-fold scaling (fit on train only)
            X_tr, X_val, y_tr, y_val = self.dataset_loader.load_fold(
                dataset_name, train_idx, val_idx, X_raw, y_raw
            )

            # Run experiment
            fold_result = self.experiment_runner.run(
                config=config,
                X_train=X_tr,
                y_train=y_tr,
                X_test=X_val,
                y_test=y_val,
                preset_name=preset_name,
                dataset_name=dataset_name,
                seed=seed,
                fold=fold_idx,
                max_epochs=max_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                early_stopping_patience=early_stopping_patience,
            )

            fold_results.append(fold_result)
            if fold_result.success:
                cv_result.n_successful_folds += 1

        cv_result.fold_results = fold_results
        cv_result.total_time_sec = time.time() - t_start

        # Aggregate metrics
        cv_result.mean_metrics, cv_result.std_metrics = self._aggregate_metrics(fold_results)

        logger.info(
            f"[CV] DONE | {dataset_name}/{preset_name}/seed{seed} | "
            f"acc={cv_result.mean_accuracy:.4f}±{cv_result.std_metrics.get('accuracy', 0):.4f} "
            f"f1={cv_result.mean_f1:.4f} "
            f"time={cv_result.total_time_sec:.1f}s"
        )

        return cv_result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_metrics(
        fold_results: List[ExperimentResult],
    ) -> tuple:
        """Computes mean ± std across successful fold results."""
        successful = [r for r in fold_results if r.success and r.metrics]
        if not successful:
            return {}, {}

        # Collect all metric keys
        all_keys = set()
        for r in successful:
            all_keys.update(r.metrics.keys())

        mean_metrics: Dict[str, float] = {}
        std_metrics: Dict[str, float] = {}

        for key in sorted(all_keys):
            values = [r.metrics.get(key, 0.0) for r in successful]
            arr = np.array(values, dtype=float)
            mean_metrics[key] = round(float(np.mean(arr)), 6)
            std_metrics[key] = round(float(np.std(arr, ddof=1 if len(arr) > 1 else 0)), 6)

        return mean_metrics, std_metrics
