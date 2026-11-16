"""
ROC and Precision-Recall Analysis Module for Aegis Quantum AI (Task 4.6).

Computes One-vs-Rest ROC-AUC, Micro/Macro ROC curves, Precision-Recall curves, Average Precision (AP),
and renders publication-grade roc_curve.png and pr_curve.png plots.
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
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from app.evaluation.evaluation_utils import safe_divide, validate_predictions_and_targets


class ROCAnalyzer:
    """
    ROC & Precision-Recall Analyzer.

    Computes One-vs-Rest multi-class ROC curves, AUC scores, Precision-Recall curves, and Average Precision.
    Saves publication-quality 'roc_curve.png' and 'pr_curve.png' plots.
    """

    @classmethod
    def analyze_and_plot(
        cls,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        class_names: Optional[List[str]] = None,
        output_dir: str = "results/evaluation",
    ) -> Dict[str, Any]:
        """
        Computes ROC and PR curve metrics and saves 'roc_curve.png' and 'pr_curve.png'.

        Parameters
        ----------
        y_true : np.ndarray
            1D array of ground truth class indices (N,).
        y_prob : np.ndarray
            2D array of class probabilities (N, num_classes).
        class_names : Optional[List[str]], default=None
        output_dir : str, default='results/evaluation'

        Returns
        -------
        Dict[str, Any]
            ROC & PR metrics dictionary.
        """
        os.makedirs(output_dir, exist_ok=True)
        num_classes = y_prob.shape[1]

        if class_names is None:
            class_names = [f"Class_{i}" for i in range(num_classes)]

        # Binarize targets for One-vs-Rest calculation
        y_bin = label_binarize(y_true, classes=list(range(num_classes)))
        if num_classes == 2 and y_bin.shape[1] == 1:
            y_bin = np.hstack([1 - y_bin, y_bin])

        # 1. Per-class ROC-AUC & PR-AP
        roc_auc_per_class = {}
        ap_per_class = {}
        fpr_dict = {}
        tpr_dict = {}
        precision_dict = {}
        recall_dict = {}

        for c in range(num_classes):
            c_name = class_names[c] if c < len(class_names) else f"Class_{c}"
            
            # ROC
            fpr, tpr, _ = roc_curve(y_bin[:, c], y_prob[:, c])
            roc_auc_val = auc(fpr, tpr)
            roc_auc_per_class[c_name] = round(float(roc_auc_val), 4)
            fpr_dict[c] = fpr
            tpr_dict[c] = tpr

            # PR
            prec, rec, _ = precision_recall_curve(y_bin[:, c], y_prob[:, c])
            ap_val = average_precision_score(y_bin[:, c], y_prob[:, c])
            ap_per_class[c_name] = round(float(ap_val), 4)
            precision_dict[c] = prec
            recall_dict[c] = rec

        # 2. Micro & Macro Averages
        fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), y_prob.ravel())
        micro_auc = float(auc(fpr_micro, tpr_micro))
        macro_auc = float(np.mean(list(roc_auc_per_class.values())))

        mean_ap = float(np.mean(list(ap_per_class.values())))

        # Plot ROC and PR curves
        roc_path = os.path.join(output_dir, "roc_curve.png")
        pr_path = os.path.join(output_dir, "pr_curve.png")

        cls._plot_roc_curve(fpr_dict, tpr_dict, roc_auc_per_class, class_names, macro_auc, micro_auc, roc_path)
        cls._plot_pr_curve(precision_dict, recall_dict, ap_per_class, class_names, mean_ap, pr_path)

        return {
            "roc_auc_per_class": roc_auc_per_class,
            "macro_auc": round(macro_auc, 4),
            "micro_auc": round(micro_auc, 4),
            "average_precision_per_class": ap_per_class,
            "mean_average_precision": round(mean_ap, 4),
            "roc_plot_path": roc_path,
            "pr_plot_path": pr_path,
        }

    @staticmethod
    def _plot_roc_curve(
        fpr_dict: dict,
        tpr_dict: dict,
        auc_dict: dict,
        class_names: List[str],
        macro_auc: float,
        micro_auc: float,
        save_path: str,
    ) -> None:
        """Renders publication-grade ROC curves plot."""
        fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Chance (AUC = 0.50)")

        for c, c_name in enumerate(class_names):
            if c in fpr_dict:
                auc_val = auc_dict.get(c_name, 0.0)
                ax.plot(fpr_dict[c], tpr_dict[c], lw=2, label=f"{c_name} (AUC = {auc_val:.3f})")

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
        ax.set_title(
            f"Receiver Operating Characteristic (ROC) — Aegis Quantum AI\nMacro AUC: {macro_auc:.3f} | Micro AUC: {micro_auc:.3f}",
            fontsize=12, fontweight="bold", pad=12
        )
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)

    @staticmethod
    def _plot_pr_curve(
        precision_dict: dict,
        recall_dict: dict,
        ap_dict: dict,
        class_names: List[str],
        mean_ap: float,
        save_path: str,
    ) -> None:
        """Renders publication-grade Precision-Recall curves plot."""
        fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

        for c, c_name in enumerate(class_names):
            if c in precision_dict:
                ap_val = ap_dict.get(c_name, 0.0)
                ax.plot(recall_dict[c], precision_dict[c], lw=2, label=f"{c_name} (AP = {ap_val:.3f})")

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Precision", fontsize=11, fontweight="bold")
        ax.set_title(
            f"Precision-Recall Curve — Aegis Quantum AI\nMean Average Precision (mAP): {mean_ap:.3f}",
            fontsize=12, fontweight="bold", pad=12
        )
        ax.legend(loc="lower left", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
