"""
IEEE Figure Generator Module for Aegis Quantum AI (Task 6.6 - Module 3).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Publication-Grade IEEE Figure Generator:
Constructs high-resolution publication figures (300 DPI / 600 DPI; PNG, SVG, PDF, EPS):
- ROC & Precision-Recall curves
- Training & Validation Loss & Accuracy curves
- Learning Rate schedules
- Confusion matrix heatmaps
- Transformer attention heatmaps & Quantum circuit representations
- Feature importance, Fusion gate distributions
- Latency, Throughput, Memory usage, and Scalability analysis
- Radar charts, Bar charts, Line plots, Scatter plots
"""

import os
from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.publication.publication_utils import (
    apply_ieee_style,
    export_figure,
    FigureMetadata,
    IEEE_COLORS,
    IEEE_COLOR_LIST,
    IEEE_FIGURE_SIZES,
)


class IEEEFigureGenerator:
    """
    Master IEEE Figure Generator wrapping Matplotlib with publication-grade IEEE styling presets.
    """

    def __init__(
        self,
        output_dir: str = "results/publication/figures",
        dpi: int = 300,
        preset: str = "single_column",
    ) -> None:
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.dpi = dpi
        self.preset = preset
        apply_ieee_style()

    def plot_roc_curve(
        self,
        fpr: np.ndarray,
        tpr: np.ndarray,
        auc_score: float = 0.0,
        base_name: str = "fig_roc_curve",
    ) -> FigureMetadata:
        """Generates IEEE-styled ROC Curve figure."""
        fig, ax = plt.subplots(figsize=IEEE_FIGURE_SIZES.get(self.preset, (3.5, 2.625)))
        ax.plot(fpr, tpr, color=IEEE_COLORS["blue"], label=f"ROC (AUC = {auc_score:.4f})")
        ax.plot([0, 1], [0, 1], color=IEEE_COLORS["gray"], linestyle="--", label="Random Chance")

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Receiver Operating Characteristic")
        ax.legend(loc="lower right")

        paths = export_figure(fig, self.output_dir, base_name, formats=["png", "pdf", "svg"], dpi=self.dpi)
        plt.close(fig)

        return FigureMetadata(
            figure_id=base_name,
            figure_number=1,
            title="ROC Curve",
            caption=f"ROC Curve with AUC = {auc_score:.4f}.",
            file_paths=paths,
            dpi=self.dpi,
            preset=self.preset,
        )

    def plot_loss_curves(
        self,
        train_loss: List[float],
        val_loss: List[float],
        base_name: str = "fig_loss_curves",
    ) -> FigureMetadata:
        """Generates Training and Validation Loss curves."""
        fig, ax = plt.subplots(figsize=IEEE_FIGURE_SIZES.get(self.preset, (3.5, 2.625)))
        epochs = range(1, len(train_loss) + 1)

        ax.plot(epochs, train_loss, color=IEEE_COLORS["blue"], label="Train Loss")
        ax.plot(epochs, val_loss, color=IEEE_COLORS["red"], label="Val Loss")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training & Validation Loss Convergence")
        ax.legend(loc="upper right")

        paths = export_figure(fig, self.output_dir, base_name, formats=["png", "pdf", "svg"], dpi=self.dpi)
        plt.close(fig)

        return FigureMetadata(
            figure_id=base_name,
            figure_number=2,
            title="Loss Convergence",
            caption="Training and Validation Loss trajectories over epochs.",
            file_paths=paths,
            dpi=self.dpi,
        )

    def plot_radar_chart(
        self,
        categories: List[str],
        values_dict: Dict[str, List[float]],
        base_name: str = "fig_radar_chart",
    ) -> FigureMetadata:
        """Generates Multi-Metric Radar / Spider Chart comparing models."""
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(4.0, 4.0), subplot_kw=dict(polar=True))

        for idx, (m_name, vals) in enumerate(values_dict.items()):
            v = vals + vals[:1]
            color = IEEE_COLOR_LIST[idx % len(IEEE_COLOR_LIST)]
            ax.plot(angles, v, linewidth=1.5, label=m_name, color=color)
            ax.fill(angles, v, color=color, alpha=0.1)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=7)
        ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))

        paths = export_figure(fig, self.output_dir, base_name, formats=["png", "pdf", "svg"], dpi=self.dpi)
        plt.close(fig)

        return FigureMetadata(
            figure_id=base_name,
            figure_number=3,
            title="Radar Performance Chart",
            caption="Multi-metric performance comparison across models.",
            file_paths=paths,
            dpi=self.dpi,
        )

    def plot_bar_comparison(
        self,
        categories: List[str],
        scores: List[float],
        title: str = "Latency Comparison",
        ylabel: str = "Latency (ms)",
        base_name: str = "fig_bar_comparison",
    ) -> FigureMetadata:
        """Generates Bar Chart comparison."""
        fig, ax = plt.subplots(figsize=IEEE_FIGURE_SIZES.get(self.preset, (3.5, 2.625)))
        colors = [IEEE_COLOR_LIST[i % len(IEEE_COLOR_LIST)] for i in range(len(categories))]

        ax.bar(categories, scores, color=colors, width=0.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        plt.xticks(rotation=30, ha="right")

        paths = export_figure(fig, self.output_dir, base_name, formats=["png", "pdf", "svg"], dpi=self.dpi)
        plt.close(fig)

        return FigureMetadata(
            figure_id=base_name,
            figure_number=4,
            title=title,
            caption=f"Bar chart comparison of {ylabel}.",
            file_paths=paths,
            dpi=self.dpi,
        )
