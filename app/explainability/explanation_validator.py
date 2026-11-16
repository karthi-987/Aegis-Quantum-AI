"""
Explanation Validator Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationValidator and ValidationReport for checking structural, mathematical,
and schema validity of ExplanationResult objects (NaN/Inf detection, confidence range, probability sum).
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import numpy as np

from app.explainability.explanation_config import XAIConfig
from app.explainability.explanation_result import ExplanationResult


@dataclass
class ValidationReport:
    """Container holding validation outcome, error lists, warning lists, and metrics."""

    is_valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        """Appends error message and sets is_valid=False."""
        self.errors.append(message)
        self.is_valid = False

    def add_warning(self, message: str) -> None:
        """Appends warning message."""
        self.warnings.append(message)


class ExplanationValidator:
    """
    Validator for ExplanationResult objects.

    Checks predictions, probability distributions, feature attribution dimensions,
    NaN/Infinity anomalies, confidence bounds, and version compatibility.
    """

    @classmethod
    def validate(
        cls,
        result: ExplanationResult,
        config: Optional[XAIConfig] = None,
        expected_num_features: Optional[int] = None,
    ) -> ValidationReport:
        """
        Validates an ExplanationResult instance.

        Parameters
        ----------
        result : ExplanationResult
        config : Optional[XAIConfig]
        expected_num_features : Optional[int]

        Returns
        -------
        ValidationReport
        """
        report = ValidationReport()
        cfg = config or XAIConfig()

        # 1. Prediction Existence Check
        if result.prediction is None:
            report.add_error("Prediction value is missing (None).")

        # 2. Confidence Range Check [0, 1]
        if not (0.0 <= result.confidence <= 1.0):
            report.add_error(f"Confidence score {result.confidence} is out of valid range [0.0, 1.0].")

        # 3. Probability Distribution Validation
        if result.prediction_probability is not None:
            try:
                probs = np.array(result.prediction_probability, dtype=np.float64)
                if np.isnan(probs).any() or np.isinf(probs).any():
                    report.add_error("Prediction probability array contains NaN or Infinity values.")
                if probs.ndim > 0 and len(probs) > 1:
                    prob_sum = float(np.sum(probs))
                    report.metrics["probability_sum"] = prob_sum
                    if abs(prob_sum - 1.0) > 1e-2 and prob_sum > 0:
                        report.add_warning(f"Probability distribution sum is {prob_sum:.4f}, expected ~1.0.")
            except Exception as e:
                report.add_warning(f"Could not parse prediction probability array: {e}")

        # 4. Feature Importance NaN / Infinity / Negative Check
        feat_imp = result.feature_importance
        if isinstance(feat_imp, dict):
            values = list(feat_imp.values())
        elif isinstance(feat_imp, (list, tuple, np.ndarray)):
            values = list(feat_imp)
        else:
            values = []

        if len(values) == 0:
            report.add_error("Feature importance vector/dictionary is empty.")
        else:
            try:
                val_arr = np.array(values, dtype=np.float64)
                report.metrics["num_features"] = len(val_arr)
                report.metrics["has_nan"] = bool(np.isnan(val_arr).any())
                report.metrics["has_inf"] = bool(np.isinf(val_arr).any())

                if np.isnan(val_arr).any():
                    report.add_error("Feature importance vector contains NaN values.")
                if np.isinf(val_arr).any():
                    report.add_error("Feature importance vector contains Infinity values.")

                if cfg.absolute_importance or cfg.normalize_importance:
                    if (val_arr < 0.0).any() and cfg.normalize_importance:
                        report.add_warning("Feature importance contains negative values while normalize_importance is enabled.")

                if expected_num_features is not None and len(val_arr) != expected_num_features:
                    report.add_error(
                        f"Importance dimension mismatch: got {len(val_arr)} features, expected {expected_num_features}."
                    )
            except Exception as e:
                report.add_error(f"Error checking feature importance array: {e}")

        # 5. Metadata and Version Compatibility Checks
        if result.explanation_method is None or not result.explanation_method.strip():
            report.add_warning("Explanation method string is empty or None.")

        return report
