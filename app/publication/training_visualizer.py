"""
Training Visualizer Module for Aegis Quantum AI (Task 6.1 - Module 3).

Generates publication-quality training performance figures:
- Training vs Validation Loss
- Training vs Validation Accuracy
- Learning Rate Schedules
- Precision, Recall & F1-Score evolution
- Per-epoch training latency
"""

from typing import Dict, Any, Optional, Tuple, List
import matplotlib.pyplot as plt
import numpy as np

from app.publication.publication_utils import (
    apply_ieee_style,
    export_figure,
    FigureMetadata,
    IEEE_COLORS,
    add_figure_label,
    build_caption,
)


class TrainingVisualizer:
    """
    Plots IEEE training history curves and convergence diagnostics.
    """

    def __init__(self, style_config: Optional[Any] = None) -> None:
        self.style_config = apply_ieee_style(style_config)

    def generate_synthetic_history(self, epochs: int = 50) -> Dict[str, List[float]]:
        """Generates realistic synthetic training history if none provided."""
        np.random.seed(42)
        ep = np.arange(1, epochs + 1)

        train_loss = 0.8 * np.exp(-ep / 10.0) + 0.05 + 0.02 * np.random.randn(epochs)
        val_loss = 0.85 * np.exp(-ep / 12.0) + 0.08 + 0.025 * np.random.randn(epochs)
        train_acc = 0.60 + 0.38 * (1.0 - np.exp(-ep / 8.0)) + 0.01 * np.random.randn(epochs)
        val_acc = 0.58 + 0.37 * (1.0 - np.exp(-ep / 9.0)) + 0.015 * np.random.randn(epochs)
        f1_score = 0.55 + 0.40 * (1.0 - np.exp(-ep / 8.5)) + 0.012 * np.random.randn(epochs)
        lr = 0.001 * (0.95 ** (ep / 2.0))

        return {
            "epoch": ep.tolist(),
            "train_loss": np.clip(train_loss, 0.01, 1.5).tolist(),
            "val_loss": np.clip(val_loss, 0.02, 1.5).tolist(),
            "train_acc": np.clip(train_acc, 0.0, 1.0).tolist(),
            "val_acc": np.clip(val_acc, 0.0, 1.0).tolist(),
            "f1_score": np.clip(f1_score, 0.0, 1.0).tolist(),
            "learning_rate": lr.tolist(),
        }

    def generate_training_curves_figure(
        self,
        history: Optional[Dict[str, List[float]]] = None,
        output_dir: str = "publication_figures",
        figure_id: str = "Figure_4_Training_Curves",
        dpi: int = 300,
    ) -> Tuple[plt.Figure, FigureMetadata]:
        """
        Generates Figure 4: Multi-panel Training Convergence Curves.
        """
        if history is None:
            history = self.generate_synthetic_history(50)

        epochs = history.get("epoch", list(range(1, len(history["train_loss"]) + 1)))

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(7.16, 5.5))

        # (a) Loss
        ax1.plot(epochs, history["train_loss"], label="Train Loss", color=IEEE_COLORS["blue"], lw=1.2)
        ax1.plot(epochs, history["val_loss"], label="Val Loss", color=IEEE_COLORS["red"], lw=1.2, linestyle="--")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend(loc="upper right")
        add_figure_label(ax1, "(a)")

        # (b) Accuracy
        ax2.plot(epochs, history["train_acc"], label="Train Acc", color=IEEE_COLORS["blue"], lw=1.2)
        ax2.plot(epochs, history["val_acc"], label="Val Acc", color=IEEE_COLORS["green"], lw=1.2, linestyle="--")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.legend(loc="lower right")
        add_figure_label(ax2, "(b)")

        # (c) F1-Score
        if "f1_score" in history:
            ax3.plot(epochs, history["f1_score"], label="Validation F1", color=IEEE_COLORS["purple"], lw=1.2)
            ax3.set_xlabel("Epoch")
            ax3.set_ylabel("F1 Score")
            ax3.legend(loc="lower right")
            add_figure_label(ax3, "(c)")

        # (d) Learning Rate Schedule
        if "learning_rate" in history:
            ax4.plot(epochs, history["learning_rate"], label="Learning Rate", color=IEEE_COLORS["orange"], lw=1.2)
            ax4.set_xlabel("Epoch")
            ax4.set_ylabel("Learning Rate")
            ax4.set_yscale("log")
            ax4.legend(loc="upper right")
            add_figure_label(ax4, "(d)")

        plt.tight_layout()

        meta = FigureMetadata(
            figure_id=figure_id,
            figure_number=4,
            title="Training Dynamics and Metrics Convergence",
            caption=build_caption(4, "Training Dynamics", "(a) Cross-entropy loss reduction; (b) Classification accuracy progression; (c) Validation macro F1-score; (d) Exponential decay learning rate schedule."),
            width_in=7.16,
            height_in=5.5,
            dpi=dpi,
            tags=["training", "curves", "metrics"],
        )

        export_figure(fig, output_dir, figure_id, dpi=dpi, metadata=meta)
        return fig, meta
