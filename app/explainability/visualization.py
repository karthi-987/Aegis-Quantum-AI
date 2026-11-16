"""
XAI Visualization Module for Aegis Quantum AI (Task 5.1).

Renders publication-grade plots for Feature Importance, Attention Heatmaps, Quantum Importance,
and Hybrid Classical-Quantum Contribution breakdown graphs.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class XAIVisualizer:
    """
    Publication-Grade XAI Visualizer.

    Generates bar charts, attention heatmaps, pie charts, and quantum sensitivity plots.
    """

    @staticmethod
    def plot_feature_importance(
        importance_tuples: List[Tuple[str, float]],
        save_path: str,
        top_k: int = 15,
    ) -> str:
        """
        Renders horizontal bar chart of top-K feature importances.

        Parameters
        ----------
        importance_tuples : List[Tuple[str, float]]
        save_path : str
        top_k : int, default=15

        Returns
        -------
        str
            Saved figure path.
        """
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        top_tuples = importance_tuples[:top_k][::-1]  # Highest at top

        names = [t[0] for t in top_tuples]
        scores = [t[1] for t in top_tuples]

        fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
        bars = ax.barh(names, scores, color="#1f77b4", edgecolor="black", alpha=0.85)

        ax.set_xlabel("Normalized Feature Importance", fontsize=11, fontweight="bold")
        ax.set_title(f"Top-{min(top_k, len(names))} Feature Importance — Aegis Quantum AI", fontsize=12, fontweight="bold", pad=12)
        ax.grid(True, linestyle="--", alpha=0.5, axis="x")

        # Label bars
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2.0, f"{w:.4f}", va="center", fontsize=8)

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)

        return save_path

    @staticmethod
    def plot_attention_heatmap(
        attention_matrix: np.ndarray,
        save_path: str,
        title: str = "Threat Attention Refinement Heatmap",
        labels: Optional[List[str]] = None,
    ) -> str:
        """
        Renders attention matrix heatmap.

        Parameters
        ----------
        attention_matrix : np.ndarray
            2D attention matrix.
        save_path : str
        title : str
        labels : Optional[List[str]]

        Returns
        -------
        str
        """
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
        im = ax.imshow(attention_matrix, cmap="magma", aspect="auto")
        fig.colorbar(im, ax=ax, label="Attention Weight Value")

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Key / Sequence Index", fontsize=11, fontweight="bold")
        ax.set_ylabel("Query / Head Index", fontsize=11, fontweight="bold")

        if labels is not None and len(labels) == attention_matrix.shape[1]:
            ax.set_xticks(np.arange(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)

        return save_path

    @staticmethod
    def plot_hybrid_contributions(
        contributions: Dict[str, float],
        save_path: str,
    ) -> str:
        """
        Renders pie chart breakdown of Classical vs Quantum vs Fusion vs Residual contributions.

        Parameters
        ----------
        contributions : Dict[str, float]
            Dictionary of components and percentage contributions.
        save_path : str

        Returns
        -------
        str
        """
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        labels = list(contributions.keys())
        values = list(contributions.values())
        colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a"][:len(values)]

        fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            colors=colors,
            textprops={"fontsize": 10, "fontweight": "bold"},
            wedgeprops={"edgecolor": "black", "linewidth": 1.2},
        )

        ax.set_title("Hybrid Architecture Feature Contribution Breakdown", fontsize=12, fontweight="bold", pad=12)

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close(fig)

        return save_path
