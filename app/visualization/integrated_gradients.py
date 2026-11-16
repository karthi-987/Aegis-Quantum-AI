"""
Integrated Gradients Module for Aegis Quantum AI (Task 7.6).

Defines IntegratedGradientsVisualizer rendering Integrated Gradients, SmoothGrad, and Saliency Maps.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import VisualizationUtils


class IntegratedGradientsVisualizer:
    """
    Gradient-Based Feature Attribution & SmoothGrad Visualizer.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name

    def plot_attributions(
        self, feature_names: List[str], attributions: np.ndarray, title: str = "Integrated Gradients Attribution"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plots Gradient Attribution Bar Chart."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="ieee_single")
        attr_arr = np.asarray(attributions)

        y_pos = np.arange(len(feature_names))
        colors = ["#a6e3a1" if v >= 0 else "#f38ba8" for v in attr_arr]

        ax.barh(y_pos, attr_arr, color=colors, height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feature_names, color="#cdd6f4")
        ax.axvline(0, color="#313244", linestyle="--")
        ax.invert_yaxis()

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Attribution Score", ylabel="Feature")
        return fig, ax
