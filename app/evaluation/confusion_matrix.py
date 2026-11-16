"""
Confusion Matrix Analyzer Module for Aegis Quantum AI (Task 4.6).

Computes raw/normalized confusion matrices, per-class TP/TN/FP/FN counts, specificity, sensitivity,
and renders publication-grade confusion_matrix.png plots.
"""

import os
from typing import Dict, Any, List, Optional
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

import numpy as np
from sklearn.metrics import confusion_matrix
from app.evaluation.evaluation_utils import safe_divide, validate_predictions_and_targets


class ConfusionMatrixAnalyzer:
    """
    Confusion Matrix Analyzer.

    Computes raw and normalized confusion matrices, per-class confusion statistics (TP, TN, FP, FN,
    Sensitivity, Specificity), and renders a publication-grade heat map plot saved as 'confusion_matrix.png'.
    """

    @classmethod
    def analyze_and_plot(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: Optional[List[str]] = None,
        output_dir: str = "results/evaluation",
    ) -> Dict[str, Any]:
        """
        Analyzes confusion matrix metrics and saves 'confusion_matrix.png'.

        Parameters
        ----------
        y_true : np.ndarray
        y_pred : np.ndarray
        class_names : Optional[List[str]], default=None
        output_dir : str, default='results/evaluation'

        Returns
        -------
        Dict[str, Any]
            Confusion matrix metrics dictionary.
        """
        validate_predictions_and_targets(y_pred, y_true)
        os.makedirs(output_dir, exist_ok=True)

        num_classes = max(int(np.max(y_true)), int(np.max(y_pred))) + 1
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(num_classes)]

        raw_cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        row_sums = raw_cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(raw_cm.astype(np.float64), row_sums, out=np.zeros_like(raw_cm, dtype=np.float64), where=row_sums != 0)

        # Compute per-class TP, TN, FP, FN
        per_class_stats = {}
        for c in range(num_classes):
            tp = int(raw_cm[c, c])
            fn = int(raw_cm[c, :].sum() - tp)
            fp = int(raw_cm[:, c].sum() - tp)
            tn = int(raw_cm.sum() - (tp + fn + fp))

            sensitivity = safe_divide(tp, tp + fn)
            specificity = safe_divide(tn, tn + fp)
            precision = safe_divide(tp, tp + fp)
            recall = sensitivity

            c_name = class_names[c] if c < len(class_names) else f"Class_{c}"
            per_class_stats[c_name] = {
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "sensitivity": round(sensitivity, 4),
                "specificity": round(specificity, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
            }

        # Plot publication-grade Confusion Matrix Heatmap
        fig_path = os.path.join(output_dir, "confusion_matrix.png")
        cls._plot_confusion_matrix(norm_cm, raw_cm, class_names, fig_path)

        return {
            "raw_confusion_matrix": raw_cm.tolist(),
            "normalized_confusion_matrix": np.round(norm_cm, 4).tolist(),
            "per_class_statistics": per_class_stats,
            "plot_path": fig_path,
        }

    @staticmethod
    def _plot_confusion_matrix(
        norm_cm: np.ndarray,
        raw_cm: np.ndarray,
        class_names: List[str],
        save_path: str,
    ) -> None:
        """Renders publication-grade confusion matrix heatmap plot."""
        if not HAS_MATPLOTLIB:
            with open(save_path + ".txt", "w", encoding="utf-8") as f:
                f.write(str(norm_cm))
            return

        fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
        im = ax.imshow(norm_cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax)

        ticks = np.arange(len(class_names))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)

        ax.set_ylabel("True Threat Class", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Threat Class", fontsize=11, fontweight="bold")
        ax.set_title("Normalized Confusion Matrix — Aegis Quantum AI", fontsize=12, fontweight="bold", pad=12)

        # Annotate matrix cells with percentage and count
        thresh = norm_cm.max() / 2.0
        for i in range(norm_cm.shape[0]):
            for j in range(norm_cm.shape[1]):
                val = norm_cm[i, j]
                count = raw_cm[i, j]
                text = f"{val:.1%}\n({count})"
                ax.text(
                    j, i, text,
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=9
                )

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
