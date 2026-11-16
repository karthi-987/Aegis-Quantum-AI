"""
LIME Utilities Module for Aegis Quantum AI (Task 7.3).

Provides static utility methods for LIME data transformations, distance calculations,
feature ranking, batch chunking, array validation, and plotting helper routines.
"""

import os
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np

from app.explainability.xai_utils import to_numpy, normalize_importance_scores, rank_importance_scores


class LIMEUtils:
    """
    Utility static methods for LIME data processing and validations.
    """

    @staticmethod
    def normalize_lime_coefficients(coefficients: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        """Normalizes LIME coefficients vector or matrix rows to sum to 1.0."""
        c = to_numpy(coefficients)
        if c.ndim == 1:
            return normalize_importance_scores(c, eps=eps)
        elif c.ndim == 2:
            abs_c = np.abs(c)
            row_sums = np.sum(abs_c, axis=1, keepdims=True) + eps
            return abs_c / row_sums
        return c

    @staticmethod
    def rank_lime_features(
        coefficients: Union[np.ndarray, Dict[str, float]],
        feature_names: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> List[Tuple[str, float]]:
        """Ranks features by absolute coefficient magnitude in descending order."""
        if isinstance(coefficients, dict):
            sorted_items = sorted(coefficients.items(), key=lambda x: abs(x[1]), reverse=True)
            return sorted_items[:top_k]
        c_np = np.abs(to_numpy(coefficients)).flatten()
        return rank_importance_scores(c_np, feature_names=feature_names)[:top_k]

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
    def validate_lime_inputs(model: Any, instance: Any) -> Tuple[bool, List[str]]:
        """Validates model and input instance suitability for LIME explanations."""
        errors = []
        if model is None:
            errors.append("Model instance cannot be None.")
        if instance is None:
            errors.append("Target instance cannot be None.")
        return len(errors) == 0, errors
