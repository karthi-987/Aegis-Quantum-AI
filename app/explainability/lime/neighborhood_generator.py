"""
Neighborhood Generator Module for Aegis Quantum AI (Task 7.3).

Defines NeighborhoodGenerator for producing local instance perturbations (Gaussian, Uniform, Stratified),
distance metrics (Euclidean, Cosine, Manhattan), and exponential kernel weights.
"""

from typing import Dict, Any, Optional, Tuple, Union
import numpy as np

from app.explainability.xai_utils import to_numpy, set_seed


class NeighborhoodGenerator:
    """
    Local Perturbation Generator and Kernel Distance Weighter for LIME.
    """

    @classmethod
    def generate_neighborhood(
        cls,
        instance: np.ndarray,
        num_samples: int = 500,
        strategy: str = "gaussian",
        scale_std: float = 1.0,
        feature_stds: Optional[np.ndarray] = None,
        random_seed: int = 42,
    ) -> np.ndarray:
        """
        Generates perturbed sample matrix around target instance.

        Parameters
        ----------
        instance : np.ndarray
            Target instance vector of shape (num_features,) or (1, num_features).
        num_samples : int, default=500
        strategy : str, default='gaussian'
        scale_std : float, default=1.0
        feature_stds : Optional[np.ndarray], default=None
        random_seed : int, default=42

        Returns
        -------
        np.ndarray
            Perturbed dataset matrix of shape (num_samples, num_features).
        """
        set_seed(random_seed)
        inst_np = to_numpy(instance).flatten()
        num_features = len(inst_np)

        if feature_stds is None:
            stds = np.ones(num_features, dtype=np.float32) * scale_std
        else:
            stds = to_numpy(feature_stds).flatten() * scale_std
            stds = np.maximum(stds, 1e-4)

        if strategy == "gaussian":
            noise = np.random.normal(loc=0.0, scale=stds, size=(num_samples, num_features))
            neighborhood = inst_np + noise
        elif strategy == "uniform":
            low = -2.0 * stds
            high = 2.0 * stds
            noise = np.random.uniform(low=low, high=high, size=(num_samples, num_features))
            neighborhood = inst_np + noise
        elif strategy == "stratified":
            # Half Gaussian, half uniform
            n_half = num_samples // 2
            g_noise = np.random.normal(loc=0.0, scale=stds, size=(n_half, num_features))
            u_noise = np.random.uniform(low=-2.0 * stds, high=2.0 * stds, size=(num_samples - n_half, num_features))
            noise = np.vstack([g_noise, u_noise])
            neighborhood = inst_np + noise
        else:
            raise ValueError(f"Unsupported perturbation strategy '{strategy}'.")

        # Force the first sample to be the exact unperturbed target instance
        neighborhood[0] = inst_np
        return neighborhood.astype(np.float32)

    @classmethod
    def compute_kernel_weights(
        cls,
        instance: np.ndarray,
        neighborhood: np.ndarray,
        kernel_width: Optional[float] = None,
        distance_metric: str = "euclidean",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes distances and exponential similarity kernel weights: w_i = exp(-d_i^2 / sigma^2).

        Parameters
        ----------
        instance : np.ndarray
        neighborhood : np.ndarray
        kernel_width : Optional[float]
        distance_metric : str, default='euclidean'

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (distances, kernel_weights)
        """
        inst_np = to_numpy(instance).flatten()
        neigh_np = to_numpy(neighborhood)
        if neigh_np.ndim == 1:
            neigh_np = neigh_np.reshape(1, -1)

        num_features = len(inst_np)
        if kernel_width is None or kernel_width <= 0:
            sigma = np.sqrt(num_features) * 0.75
        else:
            sigma = float(kernel_width)

        if distance_metric == "euclidean":
            distances = np.linalg.norm(neigh_np - inst_np, axis=1)
        elif distance_metric == "manhattan":
            distances = np.sum(np.abs(neigh_np - inst_np), axis=1)
        elif distance_metric == "cosine":
            inst_norm = np.linalg.norm(inst_np) + 1e-12
            neigh_norms = np.linalg.norm(neigh_np, axis=1) + 1e-12
            dots = np.dot(neigh_np, inst_np)
            cosine_sim = dots / (neigh_norms * inst_norm)
            distances = 1.0 - np.clip(cosine_sim, -1.0, 1.0)
        else:
            distances = np.linalg.norm(neigh_np - inst_np, axis=1)

        weights = np.exp(-(distances ** 2) / (sigma ** 2 + 1e-12))
        return distances.astype(np.float32), weights.astype(np.float32)
