"""
SHAP Utilities Module for Aegis Quantum AI (Task 7.2).

Provides utility functions for SHAP value normalization, feature ranking,
batching, data formatting, plotting setup, array validation, and export helpers.
"""

import os
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np

from app.explainability.xai_utils import to_numpy, normalize_importance_scores, rank_importance_scores


class SHAPUtils:
    """
    Utility static methods for SHAP data transformations and validations.
    """

    @staticmethod
    def normalize_shap_values(shap_values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        """Normalizes SHAP matrix rows or vectors to sum to 1.0."""
        s = to_numpy(shap_values)
        if s.ndim == 1:
            return normalize_importance_scores(s, eps=eps)
        elif s.ndim == 2:
            abs_s = np.abs(s)
            row_sums = np.sum(abs_s, axis=1, keepdims=True) + eps
            return abs_s / row_sums
        return s

    @staticmethod
    def aggregate_shap_values(shap_values: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """Aggregates multi-class or batch SHAP values into 1D mean absolute attribution vector."""
        if isinstance(shap_values, list):
            if len(shap_values) == 0:
                return np.array([], dtype=np.float64)
            arrs = [np.abs(to_numpy(v)) for v in shap_values]
            try:
                combined = np.mean(np.stack(arrs, axis=0), axis=0)
            except Exception:
                combined = np.abs(to_numpy(shap_values[0]))
        else:
            combined = np.abs(to_numpy(shap_values))

        if combined.ndim == 3:
            # Shape (batch, features, classes) or (classes, batch, features)
            combined = np.mean(combined, axis=(0, 2))
        elif combined.ndim == 2:
            combined = np.mean(combined, axis=0)

        return combined.flatten().astype(np.float64)

    @staticmethod
    def rank_shap_features(
        shap_values: Union[np.ndarray, List[np.ndarray]],
        feature_names: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> List[Tuple[str, float]]:
        """Ranks features by aggregated mean absolute SHAP value in descending order."""
        agg = SHAPUtils.aggregate_shap_values(shap_values)
        return rank_importance_scores(agg, feature_names=feature_names)[:top_k]

    @staticmethod
    def chunk_batch(data: np.ndarray, batch_size: int = 50) -> List[np.ndarray]:
        """Splits numpy matrix into list of smaller batch arrays."""
        d_np = to_numpy(data)
        if d_np.ndim == 1:
            return [d_np.reshape(1, -1)]

        n_samples = d_np.shape[0]
        chunks = []
        for i in range(0, n_samples, batch_size):
            chunks.append(d_np[i : i + batch_size])
        return chunks

    @staticmethod
    def validate_shap_inputs(model: Any, data: Any) -> Tuple[bool, List[str]]:
        """Validates model and input data suitability for SHAP explanations."""
        errors = []
        if model is None:
            errors.append("Model instance cannot be None.")
        if data is None:
            errors.append("Input data cannot be None.")
        return len(errors) == 0, errors
