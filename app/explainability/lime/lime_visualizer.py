"""
LIME Visualizer Module for Aegis Quantum AI (Task 7.3).

Defines LIMEVisualizer for generating high-resolution publication-quality plots:
Feature Importance Bar Chart, Local Explanation Table, Coefficient Plot,
Neighborhood Perturbation Scatter, and Prediction Comparison with IEEE styling metadata.
"""

import os
from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.explainability.visualization_metadata import VisualizationMetadata
from app.explainability.lime.lime_utils import LIMEUtils
from app.explainability.xai_utils import to_numpy, validate_feature_names
from app.core.logging import logger


class LIMEVisualizer:
    """
    Visualization Engine for LIME Explanations.
    """

    @classmethod
    def plot_bar(
        cls,
        coefficients: Union[np.ndarray, Dict[str, float]],
        feature_names: Optional[List[str]] = None,
        save_path: str = "results/lime/lime_bar.png",
        top_k: int = 10,
        viz_meta: Optional[VisualizationMetadata] = None,
    ) -> str:
        """Generates and saves LIME Feature Importance Bar Plot."""
        meta = viz_meta or VisualizationMetadata.ieee_preset("LIME Local Feature Importance")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        ranked = LIMEUtils.rank_lime_features(coefficients, feature_names=feature_names, top_k=top_k)
        names = [item[0] for item in ranked][::-1]
        scores = [item[1] for item in ranked][::-1]

        fig, ax = plt.subplots(figsize=meta.figsize, dpi=meta.dpi)
        colors = ["#2ca02c" if s >= 0 else "#d62728" for s in scores]
        ax.barh(names, scores, color=colors, edgecolor="#333333")

        meta.title = f"Top-{top_k} LIME Local Feature Importance"
        meta.xlabel = "Surrogate Model Coefficient Weight"
        meta.ylabel = "Feature Name"
        meta.apply_to_axes(ax)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=meta.dpi)
        plt.close(fig)
        return save_path

    @classmethod
    def plot_coefficients(
        cls,
        coefficients: Union[np.ndarray, Dict[str, float]],
        feature_names: Optional[List[str]] = None,
        save_path: str = "results/lime/lime_coefficients.png",
        top_k: int = 10,
        viz_meta: Optional[VisualizationMetadata] = None,
    ) -> str:
        """Generates and saves LIME Coefficient Magnitude Plot."""
        meta = viz_meta or VisualizationMetadata.ieee_preset("LIME Surrogate Coefficients")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        ranked = LIMEUtils.rank_lime_features(coefficients, feature_names=feature_names, top_k=top_k)
        names = [item[0] for item in ranked]
        scores = [item[1] for item in ranked]

        fig, ax = plt.subplots(figsize=meta.figsize, dpi=meta.dpi)
        ax.stem(names, scores, linefmt="b-", markerfmt="bo", basefmt="r-")
        plt.xticks(rotation=45, ha="right")

        meta.title = "LIME Linear Surrogate Coefficients"
        meta.xlabel = "Feature Name"
        meta.ylabel = "Coefficient Value"
        meta.apply_to_axes(ax)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=meta.dpi)
        plt.close(fig)
        return save_path

    @classmethod
    def plot_neighborhood(
        cls,
        distances: np.ndarray,
        weights: np.ndarray,
        save_path: str = "results/lime/lime_neighborhood.png",
        viz_meta: Optional[VisualizationMetadata] = None,
    ) -> str:
        """Generates and saves LIME Neighborhood Perturbation Weighting Scatter Plot."""
        meta = viz_meta or VisualizationMetadata.ieee_preset("LIME Neighborhood Weighting")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        dist_np = to_numpy(distances)
        w_np = to_numpy(weights)

        fig, ax = plt.subplots(figsize=meta.figsize, dpi=meta.dpi)
        scatter = ax.scatter(dist_np, w_np, c=w_np, cmap="viridis", alpha=0.7, edgecolors="none")
        plt.colorbar(scatter, ax=ax, label="Kernel Weight (w_i)")

        meta.title = "Local Distance vs Kernel Weight Distribution"
        meta.xlabel = "Distance to Target Instance (d_i)"
        meta.ylabel = "Kernel Weight (w_i = exp(-d^2 / sigma^2))"
        meta.apply_to_axes(ax)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=meta.dpi)
        plt.close(fig)
        return save_path

    @classmethod
    def generate_all_plots(
        cls,
        coefficients: Union[np.ndarray, Dict[str, float]],
        distances: np.ndarray,
        weights: np.ndarray,
        feature_names: Optional[List[str]] = None,
        output_dir: str = "results/lime",
        top_k: int = 10,
    ) -> Dict[str, str]:
        """Generates bar, coefficients, and neighborhood plots in output directory."""
        os.makedirs(output_dir, exist_ok=True)

        bar_path = os.path.join(output_dir, "lime_bar.png")
        coeff_path = os.path.join(output_dir, "lime_coefficients.png")
        neigh_path = os.path.join(output_dir, "lime_neighborhood.png")

        cls.plot_bar(coefficients, feature_names=feature_names, save_path=bar_path, top_k=top_k)
        cls.plot_coefficients(coefficients, feature_names=feature_names, save_path=coeff_path, top_k=top_k)
        cls.plot_neighborhood(distances, weights, save_path=neigh_path)

        return {
            "lime_bar": bar_path,
            "lime_coefficients": coeff_path,
            "lime_neighborhood": neigh_path,
        }

    @staticmethod
    def _create_fallback_plot(save_path: str, title: str, meta: VisualizationMetadata) -> None:
        """Helper generating placeholder plot when primary matplotlib rendering fails."""
        fig, ax = plt.subplots(figsize=meta.figsize, dpi=meta.dpi)
        ax.text(0.5, 0.5, title, ha="center", va="center", fontsize=meta.title_fontsize)
        meta.title = title
        meta.apply_to_axes(ax)
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=meta.dpi)
        plt.close(fig)
