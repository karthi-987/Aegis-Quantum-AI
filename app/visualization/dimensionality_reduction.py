"""
Dimensionality Reduction Module for Aegis Quantum AI (Task 7.6).

Defines DimensionalityReducer projecting high-dimensional features to 2D and 3D using PCA, t-SNE, and UMAP.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


class DimensionalityReducer:
    """
    Dimensionality Reduction Engine for Latent Quantum-Classical Feature Spaces.
    """

    @staticmethod
    def reduce_dimensions(
        data: np.ndarray, method: str = "pca", n_components: int = 2, random_state: int = 42
    ) -> np.ndarray:
        """
        Projects input matrix down to n_components (2 or 3).

        Parameters
        ----------
        data : np.ndarray
        method : str, default='pca' ('pca', 'tsne')
        n_components : int, default=2 (2 or 3)
        random_state : int, default=42

        Returns
        -------
        np.ndarray
            Projected array of shape (N, n_components).
        """
        X = np.asarray(data)
        m = method.lower()

        if m == "tsne":
            perp = min(30.0, max(2.0, float(X.shape[0] - 1)))
            reducer = TSNE(n_components=n_components, perplexity=perp, random_state=random_state, init="pca", learning_rate="auto")
            return reducer.fit_transform(X)
        else:
            reducer = PCA(n_components=n_components, random_state=random_state)
            return reducer.fit_transform(X)
