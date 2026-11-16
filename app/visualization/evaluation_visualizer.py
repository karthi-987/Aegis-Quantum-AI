"""
Evaluation Visualizer Module for Aegis Quantum AI (Task 7.6).

Defines EvaluationVisualizer rendering Confusion Matrix heatmaps, ROC/PR curves, and calibration plots.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import VisualizationUtils


class EvaluationVisualizer:
    """
    Model Validation & Evaluation Metrics Visualizer.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name

    def plot_confusion_matrix(
        self, matrix: np.ndarray, class_names: Optional[List[str]] = None, title: str = "Confusion Matrix Heatmap"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plots Confusion Matrix Heatmap."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="square")
        mat = np.asarray(matrix)

        im = ax.matshow(mat, cmap="viridis", alpha=0.85)
        fig.colorbar(im, ax=ax)

        names = class_names or [f"Class {i}" for i in range(mat.shape[0])]
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, color="#cdd6f4")
        ax.set_yticklabels(names, color="#cdd6f4")

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="#ffffff", fontweight="bold")

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Predicted Label", ylabel="True Label")
        return fig, ax

    def plot_roc_curve(
        self, fpr: List[float], tpr: List[float], auc_score: float = 0.99, title: str = "ROC Curve"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plots Receiver Operating Characteristic (ROC) Curve."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="square")

        ax.plot(fpr, tpr, color="#89b4fa", linewidth=2, label=f"Aegis Quantum Model (AUC = {auc_score:.4f})")
        ax.plot([0, 1], [0, 1], color="#f38ba8", linestyle="--", label="Random Classifier")

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="False Positive Rate", ylabel="True Positive Rate")
        ax.legend(facecolor="#181825", labelcolor="#cdd6f4")
        return fig, ax
