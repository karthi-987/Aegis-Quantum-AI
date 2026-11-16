"""
Transformer Attention Plotter Module for Aegis Quantum AI (Task 6.2 Module 2).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Transformer Attention Visualizer:
Renders multi-head self-attention heatmaps, layer-wise attention comparison,
attention rollout, average attention matrices, and feature-relationship heatmaps.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import (
    apply_theme,
    safe_json_serialize,
    VisualizationConfig,
)


class AttentionPlotter:
    """
    Plots self-attention matrices, multi-head heatmaps, and attention rollouts.
    """

    def __init__(self, config: Optional[VisualizationConfig] = None) -> None:
        self.config = apply_theme(config)
        self.palette = self.config.get_palette()

    def plot_head_heatmaps(
        self,
        attn_matrix: np.ndarray,
        head_names: Optional[List[str]] = None,
        feature_names: Optional[List[str]] = None,
        title: str = "Multi-Head Attention Heatmaps",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Renders multi-head self-attention weight heatmaps.

        Parameters
        ----------
        attn_matrix : np.ndarray
            3D tensor/array of shape (num_heads, num_features, num_features) or 2D array (num_features, num_heads).
        head_names : Optional[List[str]], default=None
        feature_names : Optional[List[str]], default=None
        title : str

        Returns
        -------
        Tuple[plt.Figure, Dict[str, Any]]
        """
        attn = np.asarray(attn_matrix)

        if attn.ndim == 2:
            fig, ax = plt.subplots(figsize=self.config.figure_size)
            im = ax.imshow(attn, cmap="viridis", aspect="auto")
            fig.colorbar(im, ax=ax)
            ax.set_xlabel("Attention Heads")
            ax.set_ylabel("Input Features")
            ax.set_title(title, fontsize=10, fontweight="bold")
            plt.tight_layout()
            return fig, {"shape": list(attn.shape), "type": "2d_attention"}

        num_heads = attn.shape[0]
        cols = min(num_heads, 4)
        rows = (num_heads + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(7.16, 2.5 * rows))
        if rows * cols == 1:
            axes = np.array([axes])
        axes_flat = axes.flatten()

        for idx in range(num_heads):
            ax = axes_flat[idx]
            im = ax.imshow(attn[idx], cmap="magma", interpolation="nearest")
            head_label = head_names[idx] if head_names and idx < len(head_names) else f"Head {idx+1}"
            ax.set_title(head_label, fontsize=8, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        # Hide extra subplots
        for idx in range(num_heads, len(axes_flat)):
            axes_flat[idx].axis("off")

        fig.suptitle(title, fontsize=10, fontweight="bold", y=0.98)
        plt.tight_layout()

        metadata = {
            "title": title,
            "num_heads": num_heads,
            "feature_dim": attn.shape[1],
        }

        return fig, safe_json_serialize(metadata)

    def plot_attention_rollout(
        self,
        layer_attentions: List[np.ndarray],
        title: str = "Attention Rollout Across Layers",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Computes and plots layer-by-layer attention rollout matrix.
        """
        result = np.eye(layer_attentions[0].shape[-1])

        for attn in layer_attentions:
            head_avg = np.mean(attn, axis=0) if attn.ndim == 3 else attn
            head_avg = head_avg + np.eye(head_avg.shape[0])
            head_avg = head_avg / np.sum(head_avg, axis=-1, keepdims=True)
            result = np.matmul(result, head_avg)

        fig, ax = plt.subplots(figsize=self.config.figure_size)
        im = ax.imshow(result, cmap="Blues", interpolation="nearest")
        fig.colorbar(im, ax=ax)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Target Features")
        ax.set_ylabel("Source Features")
        plt.tight_layout()

        return fig, {"layers": len(layer_attentions), "type": "attention_rollout"}
