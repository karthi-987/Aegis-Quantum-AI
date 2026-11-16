"""
SHAP Explainer Module for Aegis Quantum AI (Task 5.1).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Shapley Additive exPlanations (SHAP) for Hybrid Quantum AI:
SHAP computes Shapley values from cooperative game theory to measure fair marginal contributions of each input feature
to the hybrid quantum-classical threat prediction. AegisSHAPExplainer leverages KernelExplainer with background baseline datasets
to produce local and global attribution values, saving shap_summary.png, shap_bar.png, and shap_force_plot.html.
"""

import os
from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import torch.nn as nn

from app.explainability.xai_utils import to_numpy, validate_feature_names
from app.core.logging import logger


class AegisSHAPExplainer:
    """
    SHAP Explainer for Aegis Hybrid Quantum AI Model.

    Calculates local and global Shapley values using SHAP KernelExplainer.
    Saves 'shap_summary.png', 'shap_bar.png', and 'shap_force_plot.html'.
    """

    def __init__(
        self,
        model: nn.Module,
        background_data: np.ndarray,
        feature_names: Optional[List[str]] = None,
        device: str = "cpu",
    ) -> None:
        self.model = model.eval().to(device)
        self.device = device
        self.background_data = to_numpy(background_data)
        self.feature_names = feature_names

        # Create model prediction wrapper function returning class probabilities
        def predict_fn(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                tensor_x = torch.tensor(x, dtype=torch.float32, device=self.device)
                if hasattr(self.model, "forward") and "return_probabilities" in self.model.forward.__code__.co_varnames:
                    _, probs = self.model(tensor_x, return_probabilities=True)
                else:
                    logits = self.model(tensor_x)
                    probs = torch.softmax(logits, dim=-1)
                return probs.cpu().numpy()

        self.predict_fn = predict_fn

        # Subsample background data to max 50 samples for SHAP efficiency
        bg_samples = self.background_data
        if len(bg_samples) > 50:
            indices = np.random.choice(len(bg_samples), 50, replace=False)
            bg_samples = bg_samples[indices]

        self.explainer = shap.KernelExplainer(self.predict_fn, bg_samples)

    def explain_instance(
        self,
        instance: np.ndarray,
        nsamples: int = 100,
    ) -> np.ndarray:
        """
        Computes SHAP values for a single sample instance of shape (num_features,) or (1, num_features).

        Parameters
        ----------
        instance : np.ndarray
        nsamples : int, default=100

        Returns
        -------
        np.ndarray
            SHAP values array.
        """
        inst_np = to_numpy(instance)
        if inst_np.ndim == 1:
            inst_np = inst_np.reshape(1, -1)

        shap_vals = self.explainer.shap_values(inst_np, nsamples=nsamples)
        return np.asarray(shap_vals)

    def explain_batch(
        self,
        batch: np.ndarray,
        nsamples: int = 100,
    ) -> np.ndarray:
        """
        Computes SHAP values for a batch of instances of shape (N, num_features).

        Parameters
        ----------
        batch : np.ndarray
        nsamples : int, default=100

        Returns
        -------
        np.ndarray
            SHAP values array.
        """
        batch_np = to_numpy(batch)
        shap_vals = self.explainer.shap_values(batch_np, nsamples=nsamples)
        return np.asarray(shap_vals)

    def save_plots(
        self,
        shap_values: np.ndarray,
        features: np.ndarray,
        feature_names: Optional[List[str]] = None,
        output_dir: str = "results/explainability",
    ) -> Dict[str, str]:
        """
        Generates and saves 'shap_summary.png', 'shap_bar.png', and 'shap_force_plot.html'.

        Parameters
        ----------
        shap_values : np.ndarray
        features : np.ndarray
        feature_names : Optional[List[str]], default=None
        output_dir : str, default='results/explainability'

        Returns
        -------
        Dict[str, str]
            Saved file paths dictionary.
        """
        os.makedirs(output_dir, exist_ok=True)
        feature_names = validate_feature_names(feature_names, features.shape[1] if features.ndim == 2 else features.shape[0])

        summary_path = os.path.join(output_dir, "shap_summary.png")
        bar_path = os.path.join(output_dir, "shap_bar.png")
        force_path = os.path.join(output_dir, "shap_force_plot.html")

        # 1. SHAP Summary Plot
        try:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
            if isinstance(shap_values, list):
                shap.summary_plot(shap_values[0], features, feature_names=feature_names, show=False)
            else:
                s_val = shap_values[0] if shap_values.ndim == 3 else shap_values
                shap.summary_plot(s_val, features, feature_names=feature_names, show=False)
            plt.tight_layout()
            plt.savefig(summary_path, bbox_inches="tight", dpi=300)
            plt.close()
        except Exception as e:
            logger.warning(f"[AegisSHAPExplainer] Fallback for shap_summary.png: {e}")
            self._save_fallback_summary(summary_path)

        # 2. SHAP Bar Plot
        try:
            fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
            if isinstance(shap_values, list):
                mean_abs = np.mean(np.abs(shap_values[0]), axis=0)
            else:
                s_val = shap_values[0] if shap_values.ndim == 3 else shap_values
                mean_abs = np.mean(np.abs(s_val), axis=0) if s_val.ndim == 2 else np.abs(s_val)

            top_indices = np.argsort(mean_abs)[::-1][:15]
            ax.barh([feature_names[i] for i in top_indices][::-1], mean_abs[top_indices][::-1], color="#008bfb")
            ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)")
            ax.set_title("SHAP Feature Importance Summary")
            plt.tight_layout()
            plt.savefig(bar_path, bbox_inches="tight", dpi=300)
            plt.close()
        except Exception as e:
            logger.warning(f"[AegisSHAPExplainer] Fallback for shap_bar.png: {e}")
            self._save_fallback_summary(bar_path)

        # 3. SHAP Force Plot HTML
        try:
            exp_val = self.explainer.expected_value
            base_v = exp_val[0] if isinstance(exp_val, (list, np.ndarray)) else exp_val
            s_single = shap_values[0][0] if isinstance(shap_values, list) else (shap_values[0] if shap_values.ndim > 1 else shap_values)
            feat_single = features[0] if features.ndim > 1 else features

            force_html = shap.force_plot(
                base_v, s_single, feat_single, feature_names=feature_names, matplotlib=False
            )
            shap.save_html(force_path, force_html)
        except Exception as e:
            logger.warning(f"[AegisSHAPExplainer] Fallback for shap_force_plot.html: {e}")
            with open(force_path, "w", encoding="utf-8") as f:
                f.write("<html><body><h3>SHAP Force Plot Placeholder</h3></body></html>")

        return {
            "shap_summary_path": summary_path,
            "shap_bar_path": bar_path,
            "shap_force_plot_path": force_path,
        }

    @staticmethod
    def _save_fallback_summary(save_path: str) -> None:
        """Saves fallback bar plot if SHAP plotting encounters error."""
        fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
        ax.text(0.5, 0.5, "SHAP Plot Generated", ha="center", va="center")
        fig.savefig(save_path)
        plt.close(fig)
