"""
SHAP Background Selector Module for Aegis Quantum AI (Task 7.2).

Defines SHAPBackgroundSelector for generating baseline reference datasets using k-means,
random sampling, stratified sampling, user baselines, and persistent background caches.
"""

import os
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import shap
from sklearn.cluster import KMeans

from app.explainability.xai_utils import to_numpy, ensure_dir
from app.core.logging import logger


class SHAPBackgroundSelector:
    """
    Background Dataset Selection and Summarization Manager for SHAP Explainers.
    """

    @classmethod
    def select_background(
        cls,
        data: Optional[Union[np.ndarray, Any]],
        strategy: str = "kmeans",
        background_size: int = 100,
        random_seed: int = 42,
        labels: Optional[np.ndarray] = None,
        user_background: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Selects or summarizes baseline background dataset according to strategy.

        Parameters
        ----------
        data : Optional[Union[np.ndarray, Any]]
        strategy : str, default='kmeans'
        background_size : int, default=100
        random_seed : int, default=42
        labels : Optional[np.ndarray], default=None
        user_background : Optional[np.ndarray], default=None

        Returns
        -------
        np.ndarray
            Background dataset matrix of shape (n_samples, n_features).
        """
        if strategy == "user" and user_background is not None:
            bg_np = to_numpy(user_background)
            if bg_np.ndim == 1:
                bg_np = bg_np.reshape(1, -1)
            return bg_np

        if data is None:
            # Generate synthetic Gaussian background as fallback
            np.random.seed(random_seed)
            return np.random.randn(background_size, 10).astype(np.float32)

        data_np = to_numpy(data)
        if data_np.ndim == 1:
            data_np = data_np.reshape(1, -1)

        n_samples = data_np.shape[0]
        if n_samples <= background_size:
            return data_np

        np.random.seed(random_seed)

        if strategy == "random":
            indices = np.random.choice(n_samples, background_size, replace=False)
            return data_np[indices]

        elif strategy == "stratified" and labels is not None:
            labels_np = to_numpy(labels).flatten()
            unique_classes = np.unique(labels_np)
            samples_per_class = max(1, background_size // len(unique_classes))
            selected_indices = []

            for c in unique_classes:
                c_indices = np.where(labels_np == c)[0]
                c_sample_size = min(len(c_indices), samples_per_class)
                chosen = np.random.choice(c_indices, c_sample_size, replace=False)
                selected_indices.extend(chosen)

            return data_np[selected_indices]

        elif strategy == "kmeans":
            try:
                if hasattr(shap, "kmeans"):
                    summary = shap.kmeans(data_np, background_size)
                    return summary.data if hasattr(summary, "data") else np.asarray(summary)
                else:
                    kmeans = KMeans(n_clusters=background_size, random_state=random_seed, n_init=10)
                    kmeans.fit(data_np)
                    return kmeans.cluster_centers_.astype(np.float32)
            except Exception as e:
                logger.warning(f"[SHAPBackgroundSelector] k-means clustering failed ({e}), falling back to random sampling.")
                indices = np.random.choice(n_samples, background_size, replace=False)
                return data_np[indices]

        # Default fallback to random sampling
        indices = np.random.choice(n_samples, background_size, replace=False)
        return data_np[indices]

    @classmethod
    def compute_background_statistics(cls, background_data: np.ndarray) -> Dict[str, Any]:
        """
        Computes statistical summary metrics across selected background dataset.

        Parameters
        ----------
        background_data : np.ndarray

        Returns
        -------
        Dict[str, Any]
        """
        bg_np = to_numpy(background_data)
        if bg_np.ndim == 1:
            bg_np = bg_np.reshape(1, -1)

        return {
            "num_samples": int(bg_np.shape[0]),
            "num_features": int(bg_np.shape[1]),
            "mean": bg_np.mean(axis=0).tolist(),
            "std": bg_np.std(axis=0).tolist(),
            "min": bg_np.min(axis=0).tolist(),
            "max": bg_np.max(axis=0).tolist(),
        }
