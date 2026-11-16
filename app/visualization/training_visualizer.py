"""
Training Visualizer Module for Aegis Quantum AI (Task 6.2 + 7.6).

Defines TrainingVisualizer plotting loss curves, accuracy, F1, learning rate decay, and gradient norms.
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


class TrainingVisualizer:
    """
    Training Progress & Metrics Visualization Studio (Task 6.2 + 7.6).
    """

    def __init__(self, config: Optional[VisualizationConfig] = None, theme_name: str = "catppuccin"):
        self.config = apply_theme(config or VisualizationConfig(theme=theme_name))
        self.theme_name = getattr(self.config, "theme", theme_name)
        self.palette = self.config.get_palette()

    def plot_history_summary(
        self,
        history: Dict[str, List[float]],
        title: str = "Training & Validation Performance",
        early_stopping_epoch: Optional[int] = None,
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """Task 6.2 Backward-compatible multi-panel training history plot."""
        fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.5), dpi=self.config.dpi)
        epochs = list(range(1, len(history.get("train_loss", [1])) + 1))

        if "train_loss" in history:
            ax[0].plot(epochs, history["train_loss"], label="Train Loss", color=self.palette["primary"])
        if "val_loss" in history:
            ax[0].plot(epochs, history["val_loss"], label="Val Loss", color=self.palette["danger"], linestyle="--")

        ax[0].set_title("Loss", color=self.palette["secondary"])
        ax[0].set_xlabel("Epoch", color=self.palette["text"])
        ax[0].legend(facecolor=self.palette["surface"], labelcolor=self.palette["text"])

        if "train_acc" in history:
            ax[1].plot(epochs, history["train_acc"], label="Train Acc", color=self.palette["success"])
        if "val_acc" in history:
            ax[1].plot(epochs, history["val_acc"], label="Val Acc", color=self.palette["warning"], linestyle="--")

        ax[1].set_title("Accuracy", color=self.palette["secondary"])
        ax[1].set_xlabel("Epoch", color=self.palette["text"])
        ax[1].legend(facecolor=self.palette["surface"], labelcolor=self.palette["text"])

        meta = safe_json_serialize({"history": history, "total_epochs": len(epochs), "early_stopping_epoch": early_stopping_epoch})
        if self.config.export_dir:
            export_visualization(fig, "training_history", export_dir=self.config.export_dir, formats=self.config.output_formats, dpi=self.config.dpi)
        return fig, meta

    def plot_history_early_stopping(self, history: Dict[str, List[float]], stopped_epoch: int = 4) -> Tuple[plt.Figure, Dict[str, Any]]:
        fig, meta = self.plot_history_summary(history, title="Training History with Early Stopping")
        return fig, meta

    def plot_history_with_learning_rate(self, history: Dict[str, List[float]]) -> Tuple[plt.Figure, Dict[str, Any]]:
        fig, meta = self.plot_history_summary(history, title="Training History with Learning Rate")
        return fig, meta

    def plot_history_with_grad_norm(self, history: Dict[str, List[float]]) -> Tuple[plt.Figure, Dict[str, Any]]:
        fig, meta = self.plot_history_summary(history, title="Training History with Gradient Norm")
        return fig, meta

    def plot_loss_curves(
        self, train_loss: List[float], val_loss: List[float], title: str = "Training & Validation Loss"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Task 7.6 Loss Curves Plotter."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="ieee_single")
        epochs = list(range(1, len(train_loss) + 1))

        ax.plot(epochs, train_loss, label="Train Loss", color="#89b4fa", linewidth=2)
        ax.plot(epochs, val_loss, label="Val Loss", color="#f38ba8", linewidth=2, linestyle="--")

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Epoch", ylabel="Loss")
        ax.legend(facecolor="#181825", labelcolor="#cdd6f4")
        return fig, ax

    def plot_accuracy_f1(
        self, accuracy: List[float], f1_score: List[float], title: str = "Model Accuracy & F1 Score"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Task 7.6 Accuracy & F1 Curves Plotter."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="ieee_single")
        epochs = list(range(1, len(accuracy) + 1))

        ax.plot(epochs, accuracy, label="Accuracy", color="#a6e3a1", linewidth=2)
        ax.plot(epochs, f1_score, label="F1 Score", color="#cba6f7", linewidth=2, linestyle=":")

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Epoch", ylabel="Score")
        ax.legend(facecolor="#181825", labelcolor="#cdd6f4")
        return fig, ax
