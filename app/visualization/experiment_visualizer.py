"""
Experiment Visualizer Module for Aegis Quantum AI (Task 7.6).

Defines ExperimentVisualizer for comparing multi-run experiment metrics, timelines, and rankings.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import VisualizationUtils


class ExperimentVisualizer:
    """
    Multi-Experiment Metric & Learning Curve Comparison Visualizer.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name

    def plot_experiment_comparison(
        self, exp_names: List[str], metric_values: List[float], title: str = "Experiment Accuracy Comparison"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plots Multi-Experiment Metric Comparison Bar Chart."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="wide")
        y_pos = np.arange(len(exp_names))

        ax.barh(y_pos, metric_values, color="#89b4fa", height=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(exp_names, color="#cdd6f4")
        ax.invert_yaxis()

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Accuracy %", ylabel="Experiment Run")
        return fig, ax
