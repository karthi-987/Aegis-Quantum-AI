"""
Master Explainability Engine Module for Aegis Quantum AI (Task 5.1).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
AegisExplainabilityEngine coordinates SHAP explanations, LIME local surrogate models,
gradient feature importance, attention heatmaps, and quantum contribution breakdowns,
exporting publication-ready visualizations and JSON/HTML/CSV reports.
"""

from dataclasses import dataclass, field
import os
import time
from typing import Dict, Any, Optional, List, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.explainability.xai_utils import to_numpy, to_tensor
from app.explainability.feature_importance import FeatureImportanceAnalyzer
from app.explainability.shap_explainer import AegisSHAPExplainer
from app.explainability.lime_explainer import AegisLIMEExplainer
from app.explainability.attention_visualizer import AttentionVisualizer
from app.explainability.quantum_importance import QuantumImportanceAnalyzer
from app.explainability.explanation_report import ExplanationReportGenerator
from app.core.logging import logger


from app.explainability.explanation_result import ExplanationResult


class AegisExplainabilityEngine:
    """
    Master Aegis XAI Engine.

    Executes global and local model explanations using SHAP, LIME, Attention, and Quantum contribution analysis.
    """

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def explain_prediction(
        self,
        model: nn.Module,
        instance: Union[torch.Tensor, np.ndarray],
        background_data: np.ndarray,
        output_dir: str = "results/explainability",
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
    ) -> ExplanationResult:
        """
        Generates local explanation for a single prediction instance using SHAP and LIME.

        Parameters
        ----------
        model : nn.Module
        instance : Union[torch.Tensor, np.ndarray]
        background_data : np.ndarray
        output_dir : str, default='results/explainability'
        feature_names : Optional[List[str]], default=None
        class_names : Optional[List[str]], default=None

        Returns
        -------
        ExplanationResult
        """
        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        inst_np = to_numpy(instance)
        if inst_np.ndim == 1:
            inst_np = inst_np.reshape(1, -1)

        inst_tensor = to_tensor(inst_np, device=self.device)
        bg_np = to_numpy(background_data)

        logger.info(f"[AegisExplainabilityEngine] Running local prediction explanation...")

        # 1. SHAP Explanation
        shap_explainer = AegisSHAPExplainer(model, bg_np, device=self.device)
        shap_vals = shap_explainer.explain_instance(inst_np, nsamples=50)
        shap_paths = shap_explainer.save_plots(shap_vals, inst_np, feature_names=feature_names, output_dir=output_dir)

        # 2. LIME Explanation
        lime_explainer = AegisLIMEExplainer(model, bg_np, feature_names=feature_names, class_names=class_names, device=self.device)
        lime_res = lime_explainer.explain_instance(inst_np, output_dir=output_dir)

        # 3. Attention Visualization
        attn_res = AttentionVisualizer.extract_and_plot_attention(model, inst_tensor, feature_names=feature_names, output_dir=output_dir)

        # 4. Quantum Contribution Analysis
        temp_loader = DataLoader(TensorDataset(to_tensor(bg_np[:10])), batch_size=10)
        quantum_res = QuantumImportanceAnalyzer.analyze_contributions(model, temp_loader, output_dir=output_dir, device=self.device)

        # 5. Global Feature Importance on mini background
        feat_res = FeatureImportanceAnalyzer.compute_global_importance(model, temp_loader, feature_names=feature_names, device=self.device)

        # Compile and generate reports
        combined = {
            "feature_importance": feat_res,
            "shap_summary": shap_paths,
            "lime_explanation": lime_res,
            "attention_weights": attn_res,
            "quantum_importance": quantum_res,
        }
        reports = ExplanationReportGenerator.generate_all_reports(combined, output_dir=output_dir)

        return ExplanationResult(
            feature_importance=feat_res,
            shap_summary=shap_paths,
            lime_explanation=lime_res,
            attention_weights=attn_res,
            quantum_importance=quantum_res,
            generated_reports=reports,
        )

    def explain_batch(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        output_dir: str = "results/explainability",
        feature_names: Optional[List[str]] = None,
    ) -> ExplanationResult:
        """
        Generates global feature importance and contribution analysis over DataLoader batch.

        Parameters
        ----------
        model : nn.Module
        dataloader : DataLoader
        output_dir : str, default='results/explainability'
        feature_names : Optional[List[str]], default=None

        Returns
        -------
        ExplanationResult
        """
        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"[AegisExplainabilityEngine] Generating global explanations over DataLoader...")

        feat_res = FeatureImportanceAnalyzer.compute_global_importance(model, dataloader, feature_names=feature_names, device=self.device)
        quantum_res = QuantumImportanceAnalyzer.analyze_contributions(model, dataloader, output_dir=output_dir, device=self.device)

        sample_batch = next(iter(dataloader))
        sample_x = sample_batch[0] if isinstance(sample_batch, (list, tuple)) else sample_batch
        attn_res = AttentionVisualizer.extract_and_plot_attention(model, sample_x[:1].to(self.device), feature_names=feature_names, output_dir=output_dir)

        combined = {
            "feature_importance": feat_res,
            "shap_summary": {},
            "lime_explanation": {},
            "attention_weights": attn_res,
            "quantum_importance": quantum_res,
        }
        reports = ExplanationReportGenerator.generate_all_reports(combined, output_dir=output_dir)

        return ExplanationResult(
            feature_importance=feat_res,
            shap_summary={},
            lime_explanation={},
            attention_weights=attn_res,
            quantum_importance=quantum_res,
            generated_reports=reports,
        )

    def generate_global_explanation(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        output_dir: str = "results/explainability",
    ) -> ExplanationResult:
        """Alias for explain_batch."""
        return self.explain_batch(model, dataloader, output_dir=output_dir)

    def generate_local_explanation(
        self,
        model: nn.Module,
        instance: Union[torch.Tensor, np.ndarray],
        background_data: np.ndarray,
        output_dir: str = "results/explainability",
    ) -> ExplanationResult:
        """Alias for explain_prediction."""
        return self.explain_prediction(model, instance, background_data, output_dir=output_dir)
