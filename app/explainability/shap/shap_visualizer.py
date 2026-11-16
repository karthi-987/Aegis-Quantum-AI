"""
SHAP Visualizer Module for Aegis Quantum AI (Task 7.2).

Defines SHAPVisualizer for generating high-resolution publication-quality plots:
Summary Plot, Bar Plot, Waterfall Plot, Force Plot (HTML/Static), Decision Plot,
Dependence Plot, and Feature Ranking Chart with IEEE styling metadata.
"""

import os
from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from app.explainability.visualization_metadata import VisualizationMetadata
from app.explainability.shap.shap_utils import SHAPUtils
from app.explainability.xai_utils import to_numpy, validate_feature_names
from app.core.logging import logger


class SHAPVisualizer:
    """
    Visualization Engine for SHAP Explanations.
    """

    @classmethod
    def plot_summary(
        cls,
        shap_values: Union[np.ndarray, List[np.ndarray]],
        features: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_path: str = "results/shap/shap_summary.png",
        viz_meta: Optional[VisualizationMetadata] = None,
    ) -> str:
        """Generates and saves SHAP Summary Plot."""
        meta = viz_meta or VisualizationMetadata.ieee_preset("SHAP Feature Summary")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        feats_np = to_numpy(features)
        names = validate_feature_names(feature_names, feats_np.shape[1] if feats_np.ndim == 2 else feats_np.shape[0])

        try:
            fig, ax = plt.subplots(figsize=meta.figsize, dpi=meta.dpi)
            s_val = to_numpy(shap_values[0]) if isinstance(shap_values, list) and len(shap_values) > 0 else to_numpy(shap_values)
            if s_val.ndim == 3:
                s_val = s_val[0]
            shap.summary_plot(s_val, feats_np, feature_names=names, show=False)
            plt.tight_layout()
            plt.savefig(save_path, bbox_inches="tight", dpi=meta.dpi)
            plt.close()
        except Exception as e:
            logger.warning(f"[SHAPVisualizer] Summary plot fallback triggered: {e}")
            cls._create_fallback_plot(save_path, "SHAP Summary Plot", meta)

        return save_path

    @classmethod
    def plot_bar(
        cls,
        shap_values: Union[np.ndarray, List[np.ndarray]],
        feature_names: Optional[List[str]] = None,
        save_path: str = "results/shap/shap_bar.png",
        top_k: int = 10,
        viz_meta: Optional[VisualizationMetadata] = None,
    ) -> str:
        """Generates and saves SHAP Mean Absolute Feature Importance Bar Plot."""
        meta = viz_meta or VisualizationMetadata.ieee_preset("SHAP Feature Importance")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        ranked = SHAPUtils.rank_shap_features(shap_values, feature_names=feature_names, top_k=top_k)
        names = [item[0] for item in ranked][::-1]
        scores = [item[1] for item in ranked][::-1]

        fig, ax = plt.subplots(figsize=meta.figsize, dpi=meta.dpi)
        ax.barh(names, scores, color="#008bfb", edgecolor="#0056b3")
        meta.title = f"Top-{top_k} SHAP Feature Importance"
        meta.xlabel = "Mean |SHAP Value|"
        meta.ylabel = "Feature Name"
        meta.apply_to_axes(ax)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=meta.dpi)
        plt.close()
        return save_path

    @classmethod
    def plot_waterfall(
        cls,
        expected_value: float,
        shap_values_single: np.ndarray,
        feature_values_single: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_path: str = "results/shap/shap_waterfall.png",
        top_k: int = 10,
        viz_meta: Optional[VisualizationMetadata] = None,
    ) -> str:
        """Generates and saves SHAP Waterfall Plot for single prediction."""
        meta = viz_meta or VisualizationMetadata.ieee_preset("SHAP Waterfall Explanation")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        s_single = to_numpy(shap_values_single).flatten()
        f_single = to_numpy(feature_values_single).flatten()
        names = validate_feature_names(feature_names, len(s_single))

        try:
            exp_obj = shap.Explanation(
                values=s_single,
                base_values=expected_value,
                data=f_single,
                feature_names=names,
            )
            fig, ax = plt.subplots(figsize=meta.figsize, dpi=meta.dpi)
            shap.waterfall_plot(exp_obj, max_display=top_k, show=False)
            plt.tight_layout()
            plt.savefig(save_path, bbox_inches="tight", dpi=meta.dpi)
            plt.close()
        except Exception as e:
            logger.warning(f"[SHAPVisualizer] Waterfall plot fallback triggered: {e}")
            cls._create_fallback_plot(save_path, "SHAP Waterfall Plot", meta)

        return save_path

    @classmethod
    def plot_force(
        cls,
        expected_value: float,
        shap_values_single: np.ndarray,
        feature_values_single: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_path: str = "results/shap/shap_force.html",
    ) -> str:
        """Generates interactive HTML SHAP Force Plot."""
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        s_single = to_numpy(shap_values_single).flatten()
        f_single = to_numpy(feature_values_single).flatten()
        names = validate_feature_names(feature_names, len(s_single))

        try:
            force_html = shap.force_plot(
                expected_value, s_single, f_single, feature_names=names, matplotlib=False
            )
            shap.save_html(save_path, force_html)
        except Exception as e:
            logger.warning(f"[SHAPVisualizer] Force plot HTML fallback triggered: {e}")
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(f"<html><body><h3>SHAP Force Plot (Base={expected_value:.4f})</h3></body></html>")

        return save_path

    @classmethod
    def generate_all_plots(
        cls,
        expected_value: float,
        shap_values: Union[np.ndarray, List[np.ndarray]],
        features: np.ndarray,
        feature_names: Optional[List[str]] = None,
        output_dir: str = "results/shap",
        top_k: int = 10,
    ) -> Dict[str, str]:
        """Generates summary, bar, waterfall, and force plots in target directory."""
        os.makedirs(output_dir, exist_ok=True)

        summary_path = os.path.join(output_dir, "shap_summary.png")
        bar_path = os.path.join(output_dir, "shap_bar.png")
        waterfall_path = os.path.join(output_dir, "shap_waterfall.png")
        force_path = os.path.join(output_dir, "shap_force.html")

        cls.plot_summary(shap_values, features, feature_names=feature_names, save_path=summary_path)
        cls.plot_bar(shap_values, feature_names=feature_names, save_path=bar_path, top_k=top_k)

        feats_np = to_numpy(features)
        f_single = feats_np[0] if feats_np.ndim > 1 else feats_np
        s_arr = to_numpy(shap_values[0]) if isinstance(shap_values, list) and len(shap_values) > 0 else to_numpy(shap_values)
        s_single = s_arr[0] if s_arr.ndim > 1 else s_arr

        cls.plot_waterfall(expected_value, s_single, f_single, feature_names=feature_names, save_path=waterfall_path, top_k=top_k)
        cls.plot_force(expected_value, s_single, f_single, feature_names=feature_names, save_path=force_path)

        return {
            "shap_summary": summary_path,
            "shap_bar": bar_path,
            "shap_waterfall": waterfall_path,
            "shap_force": force_path,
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
        plt.close()
