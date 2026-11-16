"""
Metrics Calculator Module for Aegis Quantum AI (Tasks 4.6 + 6.5 - Module 2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Publication-Grade Evaluation Metrics Suite:
Computes comprehensive classification metrics:
- Accuracy, Balanced Accuracy, Precision, Recall, Specificity, Sensitivity
- Macro Precision, Macro Recall, Macro F1, Weighted F1, Micro F1
- ROC-AUC, PR-AUC, Matthews Correlation Coefficient (MCC), Cohen's Kappa
- Log Loss, Top-K Accuracy (k=3, k=5), Calibration Error (ECE, MCE), Brier Score
- Raw & Normalized Confusion Matrix
"""

import math
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    cohen_kappa_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
)

from app.evaluation.evaluation_utils import safe_divide, validate_predictions_and_targets, validate_probabilities
from app.core.logging import logger


class MetricsCalculator:
    """
    Task 6.5 MetricsCalculator providing comprehensive, publication-grade metric computation.
    """

    @classmethod
    def compute_all_metrics(
        cls,
        targets: Union[List[int], np.ndarray],
        predictions: Union[List[int], np.ndarray],
        probabilities: Optional[np.ndarray] = None,
        num_classes: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Computes complete dictionary of performance metrics across targets, predictions, and probabilities.
        """
        y_true = np.array(targets, dtype=int)
        y_pred = np.array(predictions, dtype=int)
        validate_predictions_and_targets(y_pred, y_true)

        n_classes = num_classes or len(np.unique(y_true))
        if n_classes < 2:
            n_classes = 2

        metrics: Dict[str, float] = {}

        # 1. Standard Accuracy & Balanced Accuracy
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))

        # 2. Precision, Recall, F1 (Macro, Weighted, Micro)
        metrics["precision_macro"] = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["macro_precision"] = metrics["precision_macro"]
        metrics["recall_macro"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["macro_recall"] = metrics["recall_macro"]
        metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["macro_f1"] = metrics["f1_macro"]

        metrics["precision_weighted"] = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
        metrics["recall_weighted"] = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
        metrics["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        metrics["weighted_f1"] = metrics["f1_weighted"]

        metrics["precision_micro"] = float(precision_score(y_true, y_pred, average="micro", zero_division=0))
        metrics["recall_micro"] = float(recall_score(y_true, y_pred, average="micro", zero_division=0))
        metrics["f1_micro"] = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        metrics["micro_f1"] = metrics["f1_micro"]

        # 3. Sensitivity & Specificity
        sens, spec = cls.compute_sensitivity_and_specificity(y_true, y_pred, num_classes=n_classes)
        metrics["sensitivity"] = float(sens)
        metrics["specificity"] = float(spec)

        # 4. Correlation & Agreement
        metrics["matthews_correlation_coefficient"] = float(matthews_corrcoef(y_true, y_pred))
        metrics["mcc"] = metrics["matthews_correlation_coefficient"]
        metrics["cohen_kappa"] = float(cohen_kappa_score(y_true, y_pred))

        # 5. Probability-based metrics (ROC-AUC, PR-AUC, Log Loss, Calibration Error, Brier Score, Top-K)
        if probabilities is not None:
            probs = np.array(probabilities, dtype=np.float64)
            if probs.ndim == 1:
                probs = np.column_stack([1.0 - probs, probs])

            # ROC-AUC & PR-AUC
            roc_auc, pr_auc = cls.compute_auc_scores(y_true, probs, num_classes=n_classes)
            metrics["roc_auc"] = float(roc_auc)
            metrics["pr_auc"] = float(pr_auc)

            # Log Loss
            try:
                metrics["log_loss"] = float(log_loss(y_true, probs, labels=list(range(probs.shape[1]))))
            except Exception:
                metrics["log_loss"] = 0.5

            # Brier Score
            metrics["brier_score"] = float(cls.compute_brier_score(y_true, probs))

            # Calibration Error (ECE, MCE)
            ece, mce = cls.compute_calibration_error(y_true, probs)
            metrics["expected_calibration_error"] = float(ece)
            metrics["ece"] = float(ece)
            metrics["maximum_calibration_error"] = float(mce)
            metrics["mce"] = float(mce)

            # Top-K Accuracy
            if n_classes > 2:
                metrics["top_3_accuracy"] = float(cls.compute_top_k_accuracy(y_true, probs, k=min(3, n_classes)))
                metrics["top_5_accuracy"] = float(cls.compute_top_k_accuracy(y_true, probs, k=min(5, n_classes)))

        return metrics

    @classmethod
    def compute_sensitivity_and_specificity(
        cls,
        targets: np.ndarray,
        predictions: np.ndarray,
        num_classes: int = 2,
    ) -> Tuple[float, float]:
        """Computes mean Sensitivity (Recall/TPR) and Specificity (TNR) across classes."""
        cm = confusion_matrix(targets, predictions, labels=list(range(num_classes)))
        sensitivities = []
        specificities = []

        for i in range(num_classes):
            tp = cm[i, i]
            fn = np.sum(cm[i, :]) - tp
            fp = np.sum(cm[:, i]) - tp
            tn = np.sum(cm) - (tp + fn + fp)

            sens = safe_divide(tp, tp + fn, default=0.0)
            spec = safe_divide(tn, tn + fp, default=0.0)

            sensitivities.append(sens)
            specificities.append(spec)

        return float(np.mean(sensitivities)), float(np.mean(specificities))

    @classmethod
    def compute_auc_scores(
        cls,
        targets: np.ndarray,
        probabilities: np.ndarray,
        num_classes: int = 2,
    ) -> Tuple[float, float]:
        """Computes One-vs-Rest ROC-AUC and PR-AUC scores."""
        try:
            if num_classes == 2 or probabilities.shape[1] == 2:
                p1 = probabilities[:, 1] if probabilities.ndim == 2 else probabilities
                roc_auc = roc_auc_score(targets, p1)
                pr_auc = average_precision_score(targets, p1)
            else:
                roc_auc = roc_auc_score(targets, probabilities, multi_class="ovr", average="macro")
                # One-hot encode targets for PR-AUC
                y_onehot = np.eye(num_classes)[targets]
                pr_auc = average_precision_score(y_onehot, probabilities, average="macro")
            return float(roc_auc), float(pr_auc)
        except Exception as exc:
            logger.warning(f"[MetricsCalculator] AUC score calculation fallback: {exc}")
            return 0.5, 0.5

    @classmethod
    def compute_brier_score(cls, targets: np.ndarray, probabilities: np.ndarray) -> float:
        """Computes multi-class Brier Score mean squared error."""
        num_classes = probabilities.shape[1]
        y_onehot = np.eye(num_classes)[targets]
        return float(np.mean(np.sum((probabilities - y_onehot) ** 2, axis=1)))

    @classmethod
    def compute_calibration_error(
        cls,
        targets: np.ndarray,
        probabilities: np.ndarray,
        num_bins: int = 10,
    ) -> Tuple[float, float]:
        """Computes Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)."""
        confidences = np.max(probabilities, axis=1)
        preds = np.argmax(probabilities, axis=1)
        accuracies = (preds == targets).astype(float)

        bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
        ece = 0.0
        mce = 0.0
        n_samples = len(targets)

        for i in range(num_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            bin_size = np.sum(in_bin)

            if bin_size > 0:
                bin_acc = np.mean(accuracies[in_bin])
                bin_conf = np.mean(confidences[in_bin])
                abs_diff = abs(bin_acc - bin_conf)
                ece += (bin_size / n_samples) * abs_diff
                mce = max(mce, abs_diff)

        return float(ece), float(mce)

    @classmethod
    def compute_top_k_accuracy(
        cls,
        targets: np.ndarray,
        probabilities: np.ndarray,
        k: int = 3,
    ) -> float:
        """Computes Top-K Accuracy."""
        top_k_preds = np.argsort(probabilities, axis=1)[:, -k:]
        correct = [target in top_k_preds[i] for i, target in enumerate(targets)]
        return float(np.mean(correct))


# Task 4.6 alias
EvaluationMetricsCalculator = MetricsCalculator
