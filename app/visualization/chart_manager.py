"""
Chart Manager Module for Aegis Quantum AI Visualization Studio (Task 7.6).

Defines ChartManager handling embedded Matplotlib, PyQtGraph, and Plotly offline chart canvases.
"""

from typing import Dict, Any, Optional, Tuple, List
import matplotlib.pyplot as plt

from app.visualization.visualization_utils import VisualizationUtils


class ChartManager:
    """
    Manager for Canvas Instances and Interactive Plot Engine.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name
        self.active_figures: Dict[str, plt.Figure] = {}

    def create_figure(
        self, figure_id: str, size_preset: str = "ieee_single", title: str = "", xlabel: str = "", ylabel: str = ""
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Creates figure and axes pair registered in active_figures map."""
        fig, ax = VisualizationUtils.get_figure(
            palette_name=self.theme_name, size_preset=size_preset, dpi=300
        )
        if title:
            ax.set_title(title)
        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)

        self.active_figures[figure_id] = fig
        return fig, ax

    def close_figure(self, figure_id: str) -> None:
        """Closes figure and frees memory resources."""
        if figure_id in self.active_figures:
            fig = self.active_figures.pop(figure_id)
            plt.close(fig)

    def close_all(self) -> None:
        """Closes all open figures."""
        for fig in self.active_figures.values():
            plt.close(fig)
        self.active_figures.clear()
