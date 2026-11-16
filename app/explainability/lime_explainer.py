"""
LIME Explainer Module for Aegis Quantum AI (Task 5.1).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Local Interpretable Model-agnostic Explanations (LIME) for Hybrid Quantum AI:
LIME builds a sparse, interpretable linear surrogate model locally around a specific threat prediction.
AegisLIMEExplainer extracts top contributing features and prediction confidences for local security analysts,
saving lime_explanation.html.
"""

import os
from typing import Dict, Any, List, Optional
import lime
import lime.lime_tabular
import numpy as np
import torch
import torch.nn as nn

from app.explainability.xai_utils import to_numpy, validate_feature_names
from app.core.logging import logger


class AegisLIMEExplainer:
    """
    LIME Explainer for Aegis Hybrid Quantum AI Model.

    Generates local surrogate linear model explanations using LIME TabularExplainer.
    Saves 'lime_explanation.html'.
    """

    def __init__(
        self,
        model: nn.Module,
        training_data: Optional[np.ndarray] = None,
        background_data: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        device: str = "cpu",
    ) -> None:
        self.model = model.eval().to(device)
        self.device = device
        data_arr = training_data if training_data is not None else background_data
        if data_arr is None:
            raise ValueError("Must provide either training_data or background_data to AegisLIMEExplainer.")
        self.training_data = to_numpy(data_arr)

        num_features = self.training_data.shape[1]
        self.feature_names = validate_feature_names(feature_names, num_features)
        self.class_names = class_names or [f"Class_{i}" for i in range(5)]

        # Create prediction probability wrapper function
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

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=self.training_data,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode="classification",
        )

    def explain_instance(
        self,
        instance: np.ndarray,
        num_features: int = 10,
        output_dir: str = "results/explainability",
    ) -> Dict[str, Any]:
        """
        Explains single prediction instance using LIME and saves 'lime_explanation.html'.

        Parameters
        ----------
        instance : np.ndarray
            1D array of shape (num_features,) or 2D array of shape (1, num_features).
        num_features : int, default=10
            Number of top features to include in explanation.
        output_dir : str, default='results/explainability'

        Returns
        -------
        Dict[str, Any]
            LIME explanation dictionary containing feature weights and HTML report path.
        """
        os.makedirs(output_dir, exist_ok=True)
        inst_np = to_numpy(instance)
        if inst_np.ndim == 2:
            inst_np = inst_np.squeeze(0)

        probs = self.predict_fn(inst_np.reshape(1, -1))[0]
        predicted_label = int(np.argmax(probs))

        # Generate LIME explanation
        exp = self.explainer.explain_instance(
            data_row=inst_np,
            predict_fn=self.predict_fn,
            num_features=num_features,
            top_labels=1,
        )

        html_path = os.path.join(output_dir, "lime_explanation.html")
        exp.save_to_file(html_path)

        # Extract feature weight tuples
        feature_weights = exp.as_list(label=predicted_label)

        logger.info(f"[AegisLIMEExplainer] Generated LIME explanation HTML saved to '{html_path}'.")
        return {
            "predicted_class": predicted_label,
            "predicted_class_name": self.class_names[predicted_label] if predicted_label < len(self.class_names) else f"Class_{predicted_label}",
            "prediction_confidence": round(float(probs[predicted_label]), 4),
            "top_features": feature_weights,
            "lime_html_path": html_path,
        }
