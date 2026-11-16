"""
Feature Importance Visualizer Module for Aegis Quantum AI (Task 6.2 Module 1).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Global & Local Feature Importance Visualization:
Renders feature importance rankings across bar plots, horizontal ranking charts,
top-K selections, and Plotly interactive charts.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import (
    apply_theme,
    export_visualization,
    safe_json_serialize,
    VisualizationConfig,
)
from app.core.logging import logger


class FeatureImportanceVisualizer:
    """
    Renders feature importance bar plots, ranking charts, and top-K selections.
    """

    def __init__(self, config: Optional[VisualizationConfig] = None) -> None:
        self.config = apply_theme(config)
        self.palette = self.config.get_palette()

    def plot_importance_bar(
        self,
        feature_importance: Union[Dict[str, float], List[float], np.ndarray],
        feature_names: Optional[List[str]] = None,
        top_k: int = 10,
        title: str = "Top Feature Importance",
        horizontal: bool = True,
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """
        Renders horizontal or vertical top-K feature importance bar chart.

        Parameters
        ----------
        feature_importance : Union[Dict[str, float], List[float], np.ndarray]
            Feature importance dictionary or vector.
        feature_names : Optional[List[str]], default=None
            Feature labels.
        top_k : int, default=10
            Number of top features to display.
        title : str, default='Top Feature Importance'
        horizontal : bool, default=True

        Returns
        -------
        Tuple[plt.Figure, Dict[str, Any]]
            Matplotlib Figure object and JSON metadata.
        """
        if isinstance(feature_importance, dict):
            names = list(feature_importance.keys())
            values = list(feature_importance.values())
        else:
            values = np.asarray(feature_importance).ravel().tolist()
            names = feature_names or [f"Feature_{i}" for i in range(len(values))]

        # Sort and take top_k
        sorted_indices = np.argsort(values)[::-1][:top_k]
        top_names = [names[i] for i in sorted_indices]
        top_values = [float(values[i]) for i in sorted_indices]

        fig, ax = plt.subplots(figsize=self.config.figure_size)

        if horizontal:
            y_pos = np.arange(len(top_names))
            ax.barh(y_pos, top_values, align="center", color=self.palette["primary"], height=0.6)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(top_names, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("Importance Score")
        else:
            x_pos = np.arange(len(top_names))
            ax.bar(x_pos, top_values, align="center", color=self.palette["primary"], width=0.6)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(top_names, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("Importance Score")

        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()

        metadata = {
            "title": title,
            "top_k": top_k,
            "top_features": top_names,
            "top_scores": top_values,
        }

        return fig, safe_json_serialize(metadata)

    def plot_interactive_plotly(
        self,
        feature_importance: Union[Dict[str, float], List[float], np.ndarray],
        feature_names: Optional[List[str]] = None,
        top_k: int = 15,
        title: str = "Interactive Feature Importance",
    ) -> Any:
        """
        Renders interactive Plotly bar chart if plotly is available.
        """
        try:
            import plotly.graph_objects as go  # type: ignore
        except ImportError:
            logger.warning("[FeatureImportanceVisualizer] Plotly is not installed. Returning None.")
            return None

        if isinstance(feature_importance, dict):
            names = list(feature_importance.keys())
            values = list(feature_importance.values())
        else:
            values = np.asarray(feature_importance).ravel().tolist()
            names = feature_names or [f"Feature_{i}" for i in range(len(values))]

        sorted_indices = np.argsort(values)[::-1][:top_k]
        top_names = [names[i] for i in sorted_indices][::-1]
        top_values = [float(values[i]) for i in sorted_indices][::-1]

        fig = go.Figure(go.Bar(
            x=top_values,
            y=top_names,
            orientation="h",
            marker=dict(color=self.palette["primary"]),
        ))
        fig.update_layout(
            title=title,
            xaxis_title="Importance Score",
            yaxis_title="Feature",
            template="plotly_dark" if self.config.dark_mode else "plotly_white",
        )

        return fig
