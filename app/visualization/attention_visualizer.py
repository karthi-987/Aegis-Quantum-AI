"""
Attention Visualizer Module for Aegis Quantum AI (Task 7.6).

Defines AttentionVisualizer for rendering Transformer self-attention head heatmaps and attention rollout.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import VisualizationUtils


class AttentionVisualizer:
    """
    Transformer Multi-Head Self-Attention Heatmap & Rollout Visualizer.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name

    def plot_attention_heatmap(
        self, attention_matrix: np.ndarray, tokens: Optional[List[str]] = None, title: str = "Attention Matrix Heatmap"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plots 2D Attention Weight Heatmap."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="square")
        mat = np.asarray(attention_matrix)

        im = ax.matshow(mat, cmap="magma", alpha=0.85)
        fig.colorbar(im, ax=ax)

        if tokens and len(tokens) == mat.shape[0]:
            ax.set_xticks(range(len(tokens)))
            ax.set_yticks(range(len(tokens)))
            ax.set_xticklabels(tokens, color="#cdd6f4", rotation=45)
            ax.set_yticklabels(tokens, color="#cdd6f4")

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Key Tokens", ylabel="Query Tokens")
        return fig, ax
