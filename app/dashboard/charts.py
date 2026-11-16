"""
Embedded Matplotlib Charting Module for Aegis Quantum AI Dashboard (Task 7.4).

Defines DashboardChartWidget for rendering realtime training curves, ROC/PR curves,
confusion matrix heatmaps, hardware telemetry, and benchmark radar charts.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

from PySide6.QtWidgets import QWidget, QVBoxLayout, QSizePolicy


class DashboardChartWidget(QWidget):
    """
    Embedded Matplotlib Canvas for Realtime PySide6 Dashboard Charts.
    """

    def __init__(
        self,
        chart_type: str = "line",
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.chart_type = chart_type
        self.title_str = title
        self.xlabel_str = xlabel
        self.ylabel_str = ylabel

        self.figure = Figure(figsize=(5, 3.5), dpi=100, facecolor="#1e1e2e")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

        self.ax = self.figure.add_subplot(111)
        self._apply_dark_style(self.ax)

    def _apply_dark_style(self, ax) -> None:
        """Applies Catppuccin dark mode styling to matplotlib Axes."""
        ax.set_facecolor("#181825")
        ax.tick_params(colors="#a6adc8", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#313244")
        if self.title_str:
            ax.set_title(self.title_str, color="#cba6f7", fontsize=11, fontweight="bold")
        if self.xlabel_str:
            ax.set_xlabel(self.xlabel_str, color="#a6adc8", fontsize=9)
        if self.ylabel_str:
            ax.set_ylabel(self.ylabel_str, color="#a6adc8", fontsize=9)
        ax.grid(True, color="#313244", linestyle="--", alpha=0.5)

    def plot_line_curves(
        self,
        series_dict: Dict[str, List[float]],
        x_values: Optional[List[float]] = None,
    ) -> None:
        """Plots real-time multi-series line curves (Loss, Accuracy, Hardware Telemetry)."""
        self.ax.clear()
        self._apply_dark_style(self.ax)

        colors = ["#89b4fa", "#a6e3a1", "#f38ba8", "#f9e2af", "#cba6f7", "#74c7ec"]
        color_idx = 0

        for label, y_data in series_dict.items():
            if not y_data:
                continue
            x = x_values if x_values and len(x_values) == len(y_data) else list(range(1, len(y_data) + 1))
            c = colors[color_idx % len(colors)]
            self.ax.plot(x, y_data, label=label, color=c, linewidth=2)
            color_idx += 1

        self.ax.legend(facecolor="#181825", edgecolor="#313244", labelcolor="#cdd6f4", fontsize=9)
        self.canvas.draw_idle()

    def plot_confusion_matrix(
        self, matrix: np.ndarray, class_names: Optional[List[str]] = None
    ) -> None:
        """Plots Confusion Matrix Heatmap."""
        self.ax.clear()
        self._apply_dark_style(self.ax)

        mat = np.asarray(matrix)
        cax = self.ax.matshow(mat, cmap="viridis", alpha=0.8)
        self.figure.colorbar(cax, ax=self.ax)

        names = class_names or [f"Class {i}" for i in range(mat.shape[0])]
        self.ax.set_xticks(range(len(names)))
        self.ax.set_yticks(range(len(names)))
        self.ax.set_xticklabels(names, color="#cdd6f4")
        self.ax.set_yticklabels(names, color="#cdd6f4")

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                self.ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="#ffffff", fontweight="bold")

        self.canvas.draw_idle()

    def plot_bar_chart(
        self, categories: List[str], values: List[float], color: str = "#89b4fa"
    ) -> None:
        """Plots Benchmark or Metric Bar Chart."""
        self.ax.clear()
        self._apply_dark_style(self.ax)

        y_pos = np.arange(len(categories))
        self.ax.barh(y_pos, values, color=color, edgecolor="#313244", height=0.6)
        self.ax.set_yticks(y_pos)
        self.ax.set_yticklabels(categories, color="#cdd6f4")
        self.ax.invert_yaxis()

        self.canvas.draw_idle()

    def plot_radar_chart(
        self, categories: List[str], values: List[float], label: str = "Metrics"
    ) -> None:
        """Plots Quantum vs Classical Benchmark Radar Chart."""
        self.figure.clear()
        ax_polar = self.figure.add_subplot(111, polar=True)
        ax_polar.set_facecolor("#181825")
        ax_polar.tick_params(colors="#a6adc8", labelsize=8)

        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        vals = list(values) + list(values)[:1]

        ax_polar.plot(angles, vals, color="#89b4fa", linewidth=2, linestyle="solid", label=label)
        ax_polar.fill(angles, vals, color="#89b4fa", alpha=0.25)
        ax_polar.set_xticks(angles[:-1])
        ax_polar.set_xticklabels(categories, color="#cdd6f4")

        self.canvas.draw_idle()
