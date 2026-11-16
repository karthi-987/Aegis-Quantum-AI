"""
Calibration Analyzer Module for Aegis Quantum AI (Task 4.6).

Computes Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and renders
reliability_diagram.png and confidence_histogram.png plots for probability calibration assessment.
"""

import os
from typing import Dict, Any, List, Tuple
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
import numpy as np
from app.evaluation.evaluation_utils import safe_divide, validate_predictions_and_targets


class CalibrationAnalyzer:
    """
    Model Probability Calibration Analyzer.

    Computes Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Reliability Diagram,
    and confidence distribution histogram. Saves 'reliability_diagram.png' and 'confidence_histogram.png'.
    """

    @classmethod
    def analyze_and_plot(
        cls,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        num_bins: int = 10,
        output_dir: str = "results/evaluation",
    ) -> Dict[str, Any]:
        """
        Calculates ECE, MCE, reliability metrics, and renders calibration plots.

        Parameters
        ----------
        y_true : np.ndarray
            1D array of true class indices (N,).
        y_prob : np.ndarray
            2D array of class probabilities (N, num_classes).
        num_bins : int, default=10
            Number of confidence bins.
        output_dir : str, default='results/evaluation'

        Returns
        -------
        Dict[str, Any]
            Calibration metrics dictionary.
        """
        os.makedirs(output_dir, exist_ok=True)

        confidences = np.max(y_prob, axis=-1)
        y_pred = np.argmax(y_prob, axis=-1)
        accuracies = (y_pred == y_true).astype(np.float64)

        bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
        ece = 0.0
        mce = 0.0

        bin_accs = []
        bin_confs = []
        bin_counts = []

        total_samples = len(y_true)

        for i in range(num_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            in_bin = (confidences > bin_lower) & (confidences <= bin_upper) if i > 0 else (confidences >= bin_lower) & (confidences <= bin_upper)
            bin_count = int(np.sum(in_bin))
            bin_counts.append(bin_count)

            if bin_count > 0:
                bin_acc = float(np.mean(accuracies[in_bin]))
                bin_conf = float(np.mean(confidences[in_bin]))
                gap = abs(bin_acc - bin_conf)

                ece += (bin_count / total_samples) * gap
                mce = max(mce, gap)

                bin_accs.append(round(bin_acc, 4))
                bin_confs.append(round(bin_conf, 4))
            else:
                bin_accs.append(0.0)
                bin_confs.append(round(float((bin_lower + bin_upper) / 2.0), 4))

        # Plots
        rel_path = os.path.join(output_dir, "reliability_diagram.png")
        conf_path = os.path.join(output_dir, "confidence_histogram.png")

        cls._plot_reliability_diagram(bin_confs, bin_accs, ece, mce, rel_path)
        cls._plot_confidence_histogram(confidences, accuracies, conf_path)

        return {
            "expected_calibration_error": round(float(ece), 4),
            "maximum_calibration_error": round(float(mce), 4),
            "num_bins": num_bins,
            "bin_accuracies": bin_accs,
            "bin_confidences": bin_confs,
            "bin_counts": bin_counts,
            "reliability_diagram_path": rel_path,
            "confidence_histogram_path": conf_path,
        }

    @staticmethod
    def _plot_reliability_diagram(
        bin_confs: List[float],
        bin_accs: List[float],
        ece: float,
        mce: float,
        save_path: str,
    ) -> None:
        """Renders Reliability Diagram (Accuracy vs. Confidence per bin)."""
        fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect Calibration")

        bins_x = np.linspace(0.05, 0.95, len(bin_confs))
        ax.bar(bins_x, bin_accs, width=0.08, alpha=0.7, color="#2b5c8f", edgecolor="black", label="Model Accuracy")
        ax.bar(bins_x, np.array(bin_confs) - np.array(bin_accs), bottom=bin_accs, width=0.08, alpha=0.3, color="red", label="Calibration Gap")

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("Confidence", fontsize=11, fontweight="bold")
        ax.set_ylabel("Accuracy", fontsize=11, fontweight="bold")
        ax.set_title(
            f"Reliability Diagram — Aegis Quantum AI\nECE: {ece:.4f} | MCE: {mce:.4f}",
            fontsize=12, fontweight="bold", pad=12
        )
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)

    @staticmethod
    def _plot_confidence_histogram(
        confidences: np.ndarray,
        accuracies: np.ndarray,
        save_path: str,
    ) -> None:
        """Renders Confidence Distribution Histogram for Correct vs Incorrect predictions."""
        fig, ax = plt.subplots(figsize=(7, 6), dpi=300)

        correct_confs = confidences[accuracies == 1.0]
        incorrect_confs = confidences[accuracies == 0.0]

        ax.hist(correct_confs, bins=15, alpha=0.6, color="green", label=f"Correct ({len(correct_confs)})", edgecolor="black")
        if len(incorrect_confs) > 0:
            ax.hist(incorrect_confs, bins=15, alpha=0.6, color="red", label=f"Incorrect ({len(incorrect_confs)})", edgecolor="black")

        ax.set_xlabel("Prediction Confidence", fontsize=11, fontweight="bold")
        ax.set_ylabel("Sample Count", fontsize=11, fontweight="bold")
        ax.set_title("Prediction Confidence Distribution — Aegis Quantum AI", fontsize=12, fontweight="bold", pad=12)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
