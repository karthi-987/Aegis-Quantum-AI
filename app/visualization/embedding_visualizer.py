"""
Embedding Visualizer Module for Aegis Quantum AI (Task 7.6).

Defines EmbeddingVisualizer rendering 2D and 3D scatter plots of projected latent representations.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import VisualizationUtils
from app.visualization.dimensionality_reduction import DimensionalityReducer


class EmbeddingVisualizer:
    """
    Latent Feature Embedding 2D/3D Scatter Visualizer.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name

    def plot_embedding_2d(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        method: str = "pca",
        class_names: Optional[List[str]] = None,
        title: str = "Latent Feature Embedding (2D)",
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plots 2D Latent Representation Scatter Plot."""
        coords = DimensionalityReducer.reduce_dimensions(features, method=method, n_components=2)
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="square")

        unique_labels = np.unique(labels)
        colors = ["#89b4fa", "#f38ba8", "#a6e3a1", "#f9e2af", "#cba6f7", "#74c7ec"]

        for idx, lbl in enumerate(unique_labels):
            mask = labels == lbl
            lbl_name = class_names[idx] if class_names and idx < len(class_names) else f"Class {lbl}"
            ax.scatter(coords[mask, 0], coords[mask, 1], label=lbl_name, color=colors[idx % len(colors)], alpha=0.8, edgecolors="none", s=25)

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=f"{title} [{method.upper()}]", xlabel="Component 1", ylabel="Component 2")
        ax.legend(facecolor="#181825", labelcolor="#cdd6f4")
        return fig, ax

    def plot_embedding_3d(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        method: str = "pca",
        title: str = "Latent Feature Embedding (3D)",
    ) -> Tuple[plt.Figure, Any]:
        """Plots 3D Latent Representation Scatter Plot."""
        coords = DimensionalityReducer.reduce_dimensions(features, method=method, n_components=3)

        fig = plt.figure(figsize=(5.5, 4.5), dpi=300, facecolor="#181825")
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("#181825")

        unique_labels = np.unique(labels)
        colors = ["#89b4fa", "#f38ba8", "#a6e3a1", "#f9e2af", "#cba6f7", "#74c7ec"]

        for idx, lbl in enumerate(unique_labels):
            mask = labels == lbl
            ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2], label=f"Class {lbl}", color=colors[idx % len(colors)], alpha=0.8, s=20)

        ax.set_title(f"{title} [{method.upper()}]", color="#cba6f7", fontsize=11, fontweight="bold")
        ax.tick_params(colors="#a6adc8")
        return fig, ax
