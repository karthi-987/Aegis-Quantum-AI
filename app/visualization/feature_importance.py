"""
Feature Importance Module for Aegis Quantum AI (Task 6.2 + 7.6).

Defines FeatureImportanceVisualizer for computing and plotting Permutation Importance and Feature Rankings.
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


class FeatureImportanceVisualizer:
    """
    Feature Importance & Permutation Score Visualizer (Task 6.2 + 7.6).
    """

    def __init__(self, config: Optional[VisualizationConfig] = None, theme_name: str = "catppuccin"):
        self.config = apply_theme(config or VisualizationConfig(theme=theme_name))
        self.theme_name = getattr(self.config, "theme", theme_name)
        self.palette = self.config.get_palette()

    def plot_importance_bar(
        self,
        feature_importance: Union[Dict[str, float], List[float], np.ndarray],
        feature_names: Optional[List[str]] = None,
        top_k: int = 10,
        title: str = "Top Feature Importance",
        horizontal: bool = True,
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """Task 6.2 Backward-compatible top-K feature importance bar plot."""
        if isinstance(feature_importance, dict):
            names = list(feature_importance.keys())
            scores = list(feature_importance.values())
        else:
            scores = list(feature_importance)
            names = feature_names or [f"Feature {i}" for i in range(len(scores))]

        k = min(top_k, len(names))
        idx = np.argsort(scores)[::-1][:k]
        top_names = [names[i] for i in idx]
        top_scores = [scores[i] for i in idx]

        fig, ax = plt.subplots(figsize=(5.0, 3.5), dpi=self.config.dpi)
        if horizontal:
            ax.barh(range(k), top_scores, color=self.palette["secondary"])
            ax.set_yticks(range(k))
            ax.set_yticklabels(top_names, color=self.palette["text"])
            ax.invert_yaxis()
            ax.set_xlabel("Importance Score", color=self.palette["text"])
        else:
            ax.bar(range(k), top_scores, color=self.palette["secondary"])
            ax.set_xticks(range(k))
            ax.set_xticklabels(top_names, color=self.palette["text"], rotation=45)
            ax.set_ylabel("Importance Score", color=self.palette["text"])

        ax.set_title(title, color=self.palette["secondary"])

        meta = safe_json_serialize({"top_features": top_names, "scores": top_scores, "top_scores": top_scores, "top_k": k})
        if self.config.export_dir:
            export_visualization(fig, "feature_importance", export_dir=self.config.export_dir, formats=self.config.output_formats, dpi=self.config.dpi)
        return fig, meta

    def plot_interactive_plotly(self, feature_importance: Any, **kwargs) -> Any:
        """Plotly interactive chart fallback."""
        return None

    def plot_top_features(
        self, feature_names: List[str], importance_scores: List[float], top_k: int = 10, title: str = "Top-K Feature Importance"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Task 7.6 Top-K Feature Importance Bar Chart."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="ieee_single")

        k = min(top_k, len(feature_names))
        names = feature_names[:k]
        scores = importance_scores[:k]
        y_pos = np.arange(k)

        ax.barh(y_pos, scores, color="#cba6f7", height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, color="#cdd6f4")
        ax.invert_yaxis()

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Importance Score", ylabel="Feature")
        return fig, ax
