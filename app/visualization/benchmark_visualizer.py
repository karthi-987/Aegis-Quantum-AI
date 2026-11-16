"""
Benchmark Visualizer Module for Aegis Quantum AI (Task 6.2 + 7.6).

Defines BenchmarkVisualizer displaying latency, throughput, memory, quantum vs classical radar charts.
Maintains 100% backward compatibility with Task 6.2 dashboard visualization.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import (
    apply_theme,
    export_visualization,
    safe_json_serialize,
    VisualizationConfig,
    VisualizationUtils,
)


class BenchmarkVisualizer:
    """
    Performance Benchmark & Hardware Trade-off Visualizer (Task 6.2 + 7.6).
    """

    def __init__(self, config: Optional[VisualizationConfig] = None, theme_name: str = "catppuccin"):
        self.config = apply_theme(config or VisualizationConfig(theme=theme_name))
        self.theme_name = getattr(self.config, "theme", theme_name)
        self.palette = self.config.get_palette()

    def plot_latency_comparison(
        self,
        batch_sizes: List[int],
        cpu_latency: List[float],
        gpu_latency: Optional[List[float]] = None,
        title: str = "Inference Latency vs Batch Size",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """Task 6.2 Backward-compatible latency comparison chart."""
        fig, ax = plt.subplots(figsize=(4.5, 3.5), dpi=self.config.dpi)
        ax.plot(batch_sizes, cpu_latency, label="CPU Latency (ms)", color=self.palette["warning"], marker="o")
        if gpu_latency:
            ax.plot(batch_sizes, gpu_latency, label="GPU Latency (ms)", color=self.palette["primary"], marker="s")

        ax.set_title(title, color=self.palette["secondary"])
        ax.set_xlabel("Batch Size", color=self.palette["text"])
        ax.set_ylabel("Latency (ms)", color=self.palette["text"])
        ax.legend(facecolor=self.palette["surface"], labelcolor=self.palette["text"])

        meta = safe_json_serialize({"batch_sizes": batch_sizes, "cpu_latency": cpu_latency, "gpu_latency": gpu_latency})
        if self.config.export_dir:
            export_visualization(fig, "benchmark_latency", export_dir=self.config.export_dir, formats=self.config.output_formats, dpi=self.config.dpi)
        return fig, meta

    def plot_radar_chart(
        self,
        categories: Union[Dict[str, float], List[str]],
        values: Optional[List[float]] = None,
        title: str = "Resource Trade-off Radar Chart",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """Task 6.2 Backward-compatible radar chart."""
        if isinstance(categories, dict):
            cats = list(categories.keys())
            vals = list(categories.values())
        else:
            cats = list(categories)
            vals = list(values or [])

        fig, ax = self.plot_radar_comparison(cats, vals, title=title)
        meta = safe_json_serialize({"categories": cats, "values": vals})
        if self.config.export_dir:
            export_visualization(fig, "benchmark_radar", export_dir=self.config.export_dir, formats=self.config.output_formats, dpi=self.config.dpi)
        return fig, meta

    def plot_throughput_bar(
        self, batch_sizes: List[str], throughput_values: List[float], title: str = "Throughput Across Batch Sizes"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Task 7.6 Throughput Bar Chart."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="ieee_single")
        y_pos = np.arange(len(batch_sizes))

        ax.barh(y_pos, throughput_values, color="#a6e3a1", height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(batch_sizes, color="#cdd6f4")
        ax.invert_yaxis()

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Samples / Second", ylabel="Batch Size")
        return fig, ax

    def plot_radar_comparison(
        self, categories: List[str], values: List[float], title: str = "Resource Trade-off Radar Chart"
    ) -> Tuple[plt.Figure, Any]:
        """Task 7.6 Quantum vs Classical Benchmark Radar Chart."""
        fig = plt.figure(figsize=(4.5, 4.5), dpi=300, facecolor="#181825")
        ax = fig.add_subplot(111, polar=True)
        ax.set_facecolor("#181825")
        ax.tick_params(colors="#a6adc8", labelsize=8)

        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        vals = list(values) + list(values)[:1]

        ax.plot(angles, vals, color="#89b4fa", linewidth=2, linestyle="solid", label="Aegis Hybrid Model")
        ax.fill(angles, vals, color="#89b4fa", alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, color="#cdd6f4")
        ax.set_title(title, color="#cba6f7", fontsize=11, fontweight="bold", pad=15)
        return fig, ax
