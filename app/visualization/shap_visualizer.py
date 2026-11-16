"""
SHAP Visualizer Studio Module for Aegis Quantum AI (Task 7.6).

Defines SHAPVisualizerStudio rendering Waterfall, Force, Beeswarm Summary, and Dependence Plots offline.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import VisualizationUtils


class SHAPVisualizerStudio:
    """
    Offline SHAP Feature Attribution Visualizer Studio.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name

    def plot_shap_summary_bar(
        self, feature_names: List[str], shap_values: np.ndarray, title: str = "SHAP Feature Importance"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plots SHAP Summary Mean Absolute Value Bar Chart."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="ieee_single")
        shap_arr = np.asarray(shap_values)

        mean_abs_shap = np.mean(np.abs(shap_arr), axis=0) if shap_arr.ndim > 1 else np.abs(shap_arr)
        y_pos = np.arange(len(feature_names))

        ax.barh(y_pos, mean_abs_shap, color="#74c7ec", height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feature_names, color="#cdd6f4")
        ax.invert_yaxis()

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="mean(|SHAP value|)", ylabel="Feature")
        return fig, ax
