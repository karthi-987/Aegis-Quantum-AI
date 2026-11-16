"""
Prediction Visualizer Module for Aegis Quantum AI (Task 6.2 Module 5).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Prediction Probability & Metrics Visualizer:
Renders prediction probability bar charts, confidence gauges, confusion matrices,
ROC curves, Precision-Recall curves, and threat class distribution histograms.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import (
    apply_theme,
    safe_json_serialize,
    VisualizationConfig,
)


class PredictionVisualizer:
    """
    Visualizes prediction probabilities, confidence gauges, ROC curves, and confusion matrices.
    """

    def __init__(self, config: Optional[VisualizationConfig] = None) -> None:
        self.config = apply_theme(config)
        self.palette = self.config.get_palette()
        self.class_labels = ["Normal", "DoS", "Probe", "R2L", "U2R"]

    def plot_prediction_probabilities(
        self,
        probabilities: Union[List[float], np.ndarray],
        class_names: Optional[List[str]] = None,
        title: str = "Threat Class Prediction Probabilities",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Renders 1D prediction probability distribution bar chart.
        """
        probs = np.asarray(probabilities).ravel()
        labels = class_names or self.class_labels[:len(probs)]

        fig, ax = plt.subplots(figsize=self.config.figure_size)
        x_pos = np.arange(len(probs))
        pred_class = int(np.argmax(probs))

        colors = [self.palette["danger"] if i == pred_class and labels[i] != "Normal" else self.palette["primary"] for i in range(len(probs))]

        bars = ax.bar(x_pos, probs, color=colors, width=0.5, align="center")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Probability")
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)

        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h * 100:.1f}%", ha="center", va="bottom", fontsize=7)

        plt.tight_layout()

        metadata = {
            "predicted_class": pred_class,
            "predicted_label": labels[pred_class] if pred_class < len(labels) else f"Class_{pred_class}",
            "confidence": float(probs[pred_class]),
            "probabilities": probs.tolist(),
        }
        return fig, safe_json_serialize(metadata)

    def plot_confidence_gauge(
        self,
        confidence: float,
        title: str = "Prediction Confidence Level",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Renders a simple progress/gauge bar for confidence level.
        """
        fig, ax = plt.subplots(figsize=(6.0, 1.5))
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.axis("off")

        # Background track
        ax.barh(0.5, 1.0, height=0.4, color="#e0e0e0", align="center")

        # Fill gauge
        color = self.palette["accent"] if confidence >= 0.85 else (self.palette["secondary"] if confidence >= 0.60 else self.palette["danger"])
        ax.barh(0.5, confidence, height=0.4, color=color, align="center")

        ax.text(0.5, 0.5, f"{confidence * 100:.1f}%", ha="center", va="center", fontsize=12, fontweight="bold", color="#ffffff")
        ax.set_title(title, fontsize=9, fontweight="bold", pad=5)
        plt.tight_layout()

        return fig, {"confidence": confidence, "level": "High" if confidence >= 0.85 else ("Medium" if confidence >= 0.60 else "Low")}

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: Optional[List[str]] = None,
        title: str = "Confusion Matrix",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Plots normalized confusion matrix heatmap.
        """
        labels = class_names or self.class_labels[:cm.shape[0]]
        cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1.0)

        fig, ax = plt.subplots(figsize=self.config.figure_size)
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)

        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)

        for i in range(len(labels)):
            for j in range(len(labels)):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", color=color, fontsize=7)

        plt.tight_layout()
        return fig, {"matrix_shape": list(cm.shape)}
