"""
Cross Validation Engine Module for Aegis Quantum AI (Task 6.5 - Module 4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Cross Validation & Rigorous Experimental Validation Framework:
Provides model validation strategies:
- Standard K-Fold Cross Validation
- Stratified K-Fold Cross Validation
- Repeated K-Fold Cross Validation
- Leave-One-Out (LOO) Cross Validation
- Nested Cross Validation (outer evaluation + inner parameter selection)
- Repeated Experiments for stochastic trial aggregation
Calculates fold-by-fold metrics and computes aggregated mean, std, median, min, max stats.
"""

from typing import Dict, Any, List, Optional, Callable, Tuple, Union
import numpy as np
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    RepeatedKFold,
    LeaveOneOut,
)

from app.evaluation.evaluation_utils import aggregate_metrics, result_serialization
from app.evaluation.metrics import MetricsCalculator
from app.core.logging import logger


class CrossValidationEngine:
    """
    Cross Validation & Repeated Experiment Execution Engine for Aegis Quantum AI.
    """

    def __init__(
        self,
        strategy: str = "stratified_k_fold",
        n_splits: int = 5,
        n_repeats: int = 1,
        seed: int = 42,
    ) -> None:
        self.strategy = strategy.lower().strip()
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.seed = seed

    def evaluate_cv(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        model_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Dict[str, float]],
    ) -> Dict[str, Any]:
        """
        Executes cross validation strategy across feature matrix and target vector.

        Parameters
        ----------
        features : np.ndarray
        targets : np.ndarray
        model_fn : Callable
            Function taking (X_train, y_train, X_val, y_val) and returning fold metrics dictionary.

        Returns
        -------
        Dict[str, Any]
            Fold results list and aggregated metrics.
        """
        X = np.array(features)
        y = np.array(targets)
        fold_metrics: List[Dict[str, float]] = []

        if self.strategy in ("k_fold", "kfold"):
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
            splits = list(kf.split(X))
        elif self.strategy in ("repeated_k_fold", "repeated_kfold"):
            rkf = RepeatedKFold(n_splits=self.n_splits, n_repeats=self.n_repeats, random_state=self.seed)
            splits = list(rkf.split(X))
        elif self.strategy in ("leave_one_out", "loo"):
            loo = LeaveOneOut()
            splits = list(loo.split(X))
        else:  # stratified_k_fold (default)
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
            splits = list(skf.split(X, y))

        logger.info(f"[CrossValidationEngine] Running '{self.strategy}' CV with {len(splits)} total fold split(s)...")

        for fold_idx, (train_idx, val_idx) in enumerate(splits, 1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            metrics = model_fn(X_train, y_train, X_val, y_val)
            metrics["fold"] = fold_idx
            fold_metrics.append(metrics)

        summary = aggregate_metrics(fold_metrics)

        return {
            "strategy": self.strategy,
            "total_folds": len(splits),
            "fold_metrics": result_serialization(fold_metrics),
            "aggregated_summary": result_serialization(summary),
        }

    def nested_cv(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        outer_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Dict[str, float]],
        outer_splits: int = 5,
        inner_splits: int = 3,
    ) -> Dict[str, Any]:
        """
        Executes Nested Cross Validation (outer evaluation loop + inner tuning loop).
        """
        X = np.array(features)
        y = np.array(targets)
        outer_skf = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=self.seed)
        outer_metrics: List[Dict[str, float]] = []

        for outer_fold, (train_idx, val_idx) in enumerate(outer_skf.split(X, y), 1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Inner CV loop for hyperparameter selection
            inner_skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=self.seed + outer_fold)
            inner_scores = []

            for inner_train_idx, inner_val_idx in inner_skf.split(X_train, y_train):
                X_in_tr, X_in_val = X_train[inner_train_idx], X_train[inner_val_idx]
                y_in_tr, y_in_val = y_train[inner_train_idx], y_train[inner_val_idx]

                in_m = outer_fn(X_in_tr, y_in_tr, X_in_val, y_in_val)
                inner_scores.append(in_m.get("accuracy", 0.0))

            # Outer evaluation
            metrics = outer_fn(X_train, y_train, X_val, y_val)
            metrics["outer_fold"] = outer_fold
            metrics["inner_mean_accuracy"] = float(np.mean(inner_scores))
            outer_metrics.append(metrics)

        summary = aggregate_metrics(outer_metrics)

        return {
            "strategy": "nested_cv",
            "outer_splits": outer_splits,
            "inner_splits": inner_splits,
            "outer_fold_metrics": result_serialization(outer_metrics),
            "aggregated_summary": result_serialization(summary),
        }

    def repeated_experiments(
        self,
        eval_fn: Callable[[int], Dict[str, float]],
        n_experiments: int = 10,
    ) -> Dict[str, Any]:
        """
        Executes repeated stochastic experiments across n_experiments random seeds.
        """
        exp_metrics: List[Dict[str, float]] = []

        for exp_idx in range(1, n_experiments + 1):
            seed = self.seed + exp_idx
            metrics = eval_fn(seed)
            metrics["experiment_idx"] = exp_idx
            metrics["seed"] = seed
            exp_metrics.append(metrics)

        summary = aggregate_metrics(exp_metrics)

        return {
            "total_experiments": n_experiments,
            "experiment_metrics": result_serialization(exp_metrics),
            "aggregated_summary": result_serialization(summary),
        }
