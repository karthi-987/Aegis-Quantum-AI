"""
Realtime Plots Module for Aegis Quantum AI Visualization Studio (Task 7.6).

Defines RealtimePlots streaming 1Hz live training curves and telemetry graphs.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt

from app.visualization.visualization_utils import VisualizationUtils


class RealtimePlots:
    """
    Real-Time Streaming Plot Generator for Training Curves & Telemetry.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name
        self.history: Dict[str, List[float]] = {}

    def update_series(self, series_name: str, value: float) -> List[float]:
        """Appends value to named series history."""
        if series_name not in self.history:
            self.history[series_name] = []
        self.history[series_name].append(float(value))
        return self.history[series_name]

    def render_realtime_figure(
        self,
        series_dict: Optional[Dict[str, List[float]]] = None,
        title: str = "Real-Time Telemetry Stream",
        xlabel: str = "Epoch / Step",
        ylabel: str = "Value",
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Renders live line plot figure for given series."""
        fig, ax = VisualizationUtils.get_figure(
            palette_name=self.theme_name, size_preset="wide", dpi=150
        )
        data = series_dict or self.history

        colors = ["#89b4fa", "#a6e3a1", "#f38ba8", "#f9e2af", "#cba6f7", "#74c7ec"]
        idx = 0

        for label, vals in data.items():
            if not vals:
                continue
            x = list(range(1, len(vals) + 1))
            c = colors[idx % len(colors)]
            ax.plot(x, vals, label=label, color=c, linewidth=2)
            idx += 1

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel=xlabel, ylabel=ylabel)
        ax.legend(facecolor="#181825", labelcolor="#cdd6f4")
        return fig, ax
