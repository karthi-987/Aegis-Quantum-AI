r"""
Fusion Visualizer Module for Aegis Quantum AI (Task 6.2 Module 4).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Residual Attention Fusion Dynamics:
Visualizes the gating coefficients $g \in [0, 1]^D$ controlling the dynamic balance
between classical representation features, quantum expectation embeddings, and residual channels.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import (
    apply_theme,
    safe_json_serialize,
    VisualizationConfig,
)


class FusionVisualizer:
    """
    Visualizes residual hybrid fusion gate coefficients and branch contribution balances.
    """

    def __init__(self, config: Optional[VisualizationConfig] = None) -> None:
        self.config = apply_theme(config)
        self.palette = self.config.get_palette()

    def plot_gate_distribution(
        self,
        gate_values: Union[List[float], np.ndarray],
        title: str = "Hybrid Fusion Gate Activation Distribution",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Plots histogram and bar distribution of fusion gate values g ∈ [0, 1].
        """
        gates = np.asarray(gate_values).ravel()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.config.figure_size)

        # Histogram
        ax1.hist(gates, bins=15, color=self.palette["accent"], edgecolor="black", alpha=0.7)
        ax1.set_xlabel("Gate Value g ∈ [0, 1]")
        ax1.set_ylabel("Count")
        ax1.set_title("Gate Histogram", fontsize=8, fontweight="bold")

        # Channel-wise stem plot
        x_pos = np.arange(len(gates))
        markerline, stemlines, baseline = ax2.stem(x_pos, gates, basefmt="k-")
        plt.setp(stemlines, color=self.palette['primary'], linewidth=1.2)
        plt.setp(markerline, color=self.palette['primary'], markersize=4)
        ax2.set_xlabel("Fusion Channel Index")
        ax2.set_ylabel("Gate Weight g_i")
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_title("Channel Gate Weights", fontsize=8, fontweight="bold")

        fig.suptitle(title, fontsize=10, fontweight="bold", y=0.98)
        plt.tight_layout()

        metadata = {
            "mean_gate_weight": float(np.mean(gates)),
            "quantum_dominance_pct": float(np.mean(gates > 0.5) * 100.0),
        }
        return fig, safe_json_serialize(metadata)

    def plot_branch_contributions(
        self,
        classical_contrib: float = 0.55,
        quantum_contrib: float = 0.30,
        residual_contrib: float = 0.15,
        title: str = "Hybrid Branch Information Contribution Breakdown",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Renders pie chart breakdown of Classical vs Quantum vs Residual feature contribution.
        """
        labels = ["Classical Branch", "Quantum Branch", "Residual Connection"]
        sizes = [classical_contrib, quantum_contrib, residual_contrib]
        colors = [self.palette["primary"], self.palette["danger"], self.palette["accent"]]

        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            autopct="%1.1f%%",
            startangle=140,
            colors=colors,
            textprops=dict(fontsize=8),
        )
        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()

        metadata = {
            "classical_share": classical_contrib,
            "quantum_share": quantum_contrib,
            "residual_share": residual_contrib,
        }
        return fig, safe_json_serialize(metadata)
