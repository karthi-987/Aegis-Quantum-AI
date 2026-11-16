"""
Master Explainer Module for Aegis Quantum AI (Task 5.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Aegis Master XAI Explainer:
Orchestrates model loading, method dispatch (SHAP, LIME, Saliency, Attention), metadata extraction,
and report generation for SOC threat analysis and IEEE publication auditability.
"""

import os
from typing import Dict, Any, Optional, Union, List
import numpy as np
import torch
import torch.nn as nn

from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.checkpoint import CheckpointManager
from app.explainability.shap_explainer import AegisSHAPExplainer
from app.explainability.lime_explainer import AegisLIMEExplainer
from app.explainability.saliency import GradientSaliencyAnalyzer
from app.explainability.attention_visualizer import AttentionVisualizer
from app.explainability.feature_importance import FeatureImportanceAnalyzer
from app.explainability.explanation_report import ExplanationReportGenerator
from app.explainability.xai_utils import to_numpy, validate_feature_names, ensure_dir
from app.core.logging import logger


class AegisExplainer:
    """
    Master Aegis Explainable AI Explainer.

    Loads PyTorch model checkpoints, executes target explanation methods (SHAP, LIME, Saliency, Attention),
    and exports comprehensive explanation artifacts.
    """

    def __init__(self, model: Optional[nn.Module] = None, device: str = "cpu") -> None:
        self.device = device
        self.model = model.to(device) if model is not None else None

    def load_model(self, checkpoint_path: str) -> nn.Module:
        """
        Loads AegisQuantumAI model from checkpoint path.

        Parameters
        ----------
        checkpoint_path : str

        Returns
        -------
        nn.Module
            Loaded model instance.
        """
        model, _ = CheckpointManager.load_checkpoint(checkpoint_path, device=self.device)
        self.model = model.to(self.device)
        self.model.eval()
        logger.info(f"[AegisExplainer] Successfully loaded model checkpoint from '{checkpoint_path}'.")
        return self.model

    def explain(
        self,
        x: Union[torch.Tensor, np.ndarray],
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        method: str = "all",
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        output_dir: str = "results/explainability",
    ) -> Dict[str, Any]:
        """
        Generates threat classification explanations for input instance x.

        Parameters
        ----------
        x : Union[torch.Tensor, np.ndarray]
            Input feature tensor of shape (1, N) or (B, N).
        background_data : Optional[Union[torch.Tensor, np.ndarray]], default=None
        method : str, default='all'
            Explanation method choice: 'shap', 'lime', 'saliency', 'attention', 'all'.
        feature_names : Optional[List[str]], default=None
        class_names : Optional[List[str]], default=None
        output_dir : str, default='results/explainability'

        Returns
        -------
        Dict[str, Any]
            Explanation metadata and artifact file paths dictionary.
        """
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() or pass model to __init__ before explaining.")

        self.model.eval()
        output_dir = ensure_dir(output_dir)

        arr_x = to_numpy(x)
        num_features = arr_x.shape[-1]
        feature_names = validate_feature_names(feature_names, num_features)

        if background_data is None:
            background_data = arr_x

        arr_bg = to_numpy(background_data)

        # Inference prediction
        with torch.no_grad():
            tensor_x = torch.tensor(arr_x[:1], dtype=torch.float32, device=self.device)
            logits = self.model(tensor_x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            pred_class = int(np.argmax(probs))
            confidence = float(probs[pred_class])

        class_label = class_names[pred_class] if class_names and pred_class < len(class_names) else f"Class_{pred_class}"

        method_choice = method.strip().lower()
        explanation_results: Dict[str, Any] = {
            "prediction": {
                "predicted_class": pred_class,
                "predicted_label": class_label,
                "confidence": round(confidence, 4),
            }
        }

        # 1. Gradient Saliency
        if method_choice in ("saliency", "all"):
            logger.info("[AegisExplainer] Computing Gradient Saliency maps...")
            sal_res = GradientSaliencyAnalyzer.analyze_all_saliency(
                self.model, arr_x[:1], target_class=pred_class, device=self.device
            )
            explanation_results["saliency"] = sal_res

        # 2. Attention Visualization
        if method_choice in ("attention", "all"):
            logger.info("[AegisExplainer] Extracting Transformer Attention weights...")
            attn_res = AttentionVisualizer.extract_and_plot_attention(
                self.model, arr_x[:1], output_dir=output_dir, device=self.device
            )
            explanation_results["attention"] = attn_res

        # 3. LIME Explainer
        if method_choice in ("lime", "all"):
            logger.info("[AegisExplainer] Running LIME Tabular Explainer...")
            lime_exp = AegisLIMEExplainer(
                model=self.model,
                background_data=arr_bg,
                feature_names=feature_names,
                class_names=class_names,
                device=self.device,
            )
            lime_res = lime_exp.explain_instance(arr_x[0], output_dir=output_dir)
            explanation_results["lime_explanation"] = lime_res

        # 4. SHAP Explainer
        if method_choice in ("shap", "all"):
            logger.info("[AegisExplainer] Running SHAP KernelExplainer...")
            shap_exp = AegisSHAPExplainer(
                model=self.model,
                background_data=arr_bg,
                feature_names=feature_names,
                device=self.device,
            )
            shap_vals = shap_exp.explain_instance(arr_x[:1])
            shap_paths = shap_exp.save_plots(shap_vals, arr_x[:1], output_dir=output_dir)
            explanation_results["shap_explanation"] = {
                "shap_values": shap_vals.tolist(),
                "plots": shap_paths,
            }

        # 5. Generate Output Reports
        report_paths = ExplanationReportGenerator.generate_all_reports(
            explanation_results, output_dir=output_dir
        )
        explanation_results["generated_reports"] = report_paths

        return explanation_results
