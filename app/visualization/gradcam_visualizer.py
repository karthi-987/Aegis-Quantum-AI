"""
Grad-CAM Visualizer Module for Aegis Quantum AI (Task 7.6).

Defines GradCAMVisualizer rendering activation heatmaps and feature map overlays.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import VisualizationUtils


class GradCAMVisualizer:
    """
    Grad-CAM Activation Map & Heatmap Visualizer.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name

    def plot_heatmap(
        self, heatmap: np.ndarray, title: str = "Grad-CAM Activation Heatmap"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plots 2D Activation Heatmap."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="square")
        mat = np.asarray(heatmap)

        im = ax.imshow(mat, cmap="jet", alpha=0.85)
        fig.colorbar(im, ax=ax)

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title)
        return fig, ax
