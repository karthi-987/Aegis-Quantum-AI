"""
Prediction Analyzer Module for Aegis Quantum AI (Task 4.6).

Analyzes prediction confidence statistics, high/low confidence error counts, and prediction entropy.
"""

from typing import Dict, Any
import numpy as np
from app.evaluation.evaluation_utils import calculate_entropy, validate_predictions_and_targets


class PredictionAnalyzer:
    """
    Prediction Confidence & Error Analyzer.

    Computes prediction confidence statistics, correct vs error confidence distributions,
    high-confidence errors (>0.80), low-confidence errors (<0.50), and entropy statistics.
    """

    @classmethod
    def analyze(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Executes prediction confidence analysis.

        Parameters
        ----------
        y_true : np.ndarray
        y_pred : np.ndarray
        y_prob : np.ndarray

        Returns
        -------
        Dict[str, Any]
            Prediction analysis statistics dictionary.
        """
        validate_predictions_and_targets(y_pred, y_true)

        confidences = np.max(y_prob, axis=-1)
        is_correct = (y_pred == y_true)

        total_samples = len(y_true)
        correct_count = int(np.sum(is_correct))
        incorrect_count = total_samples - correct_count

        mean_conf = float(np.mean(confidences))
        std_conf = float(np.std(confidences))
        min_conf = float(np.min(confidences))
        max_conf = float(np.max(confidences))

        correct_mean_conf = float(np.mean(confidences[is_correct])) if correct_count > 0 else 0.0
        incorrect_mean_conf = float(np.mean(confidences[~is_correct])) if incorrect_count > 0 else 0.0

        # High confidence errors (> 0.80) & Low confidence errors (< 0.50)
        high_conf_errors = int(np.sum((~is_correct) & (confidences >= 0.80)))
        low_conf_errors = int(np.sum((~is_correct) & (confidences < 0.50)))

        # Entropy calculations
        entropies = calculate_entropy(y_prob)
        mean_entropy = float(np.mean(entropies))
        max_entropy = float(np.max(entropies))

        # Class prediction counts
        unique_pred, pred_counts = np.unique(y_pred, return_counts=True)
        pred_distribution = {int(p): int(c) for p, c in zip(unique_pred, pred_counts)}

        return {
            "total_samples": total_samples,
            "correct_count": correct_count,
            "incorrect_count": incorrect_count,
            "mean_confidence": round(mean_conf, 4),
            "std_confidence": round(std_conf, 4),
            "min_confidence": round(min_conf, 4),
            "max_confidence": round(max_conf, 4),
            "correct_mean_confidence": round(correct_mean_conf, 4),
            "incorrect_mean_confidence": round(incorrect_mean_conf, 4),
            "high_confidence_errors": high_conf_errors,
            "low_confidence_errors": low_conf_errors,
            "mean_entropy": round(mean_entropy, 4),
            "max_entropy": round(max_entropy, 4),
            "prediction_distribution": pred_distribution,
        }
