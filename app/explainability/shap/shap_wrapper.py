"""
SHAP Model Wrapper Module for Aegis Quantum AI (Task 7.2).

Defines SHAPModelWrapper for adapting PyTorch neural networks, AegisQuantumAI models,
and scikit-learn estimators into unified prediction functions for SHAP explainers.
"""

from typing import Dict, Any, Optional, Union, Callable
import numpy as np
import torch
import torch.nn as nn

from app.explainability.xai_utils import to_numpy, to_tensor


class SHAPModelWrapper:
    """
    Adapter wrapping PyTorch, AegisQuantumAI, and scikit-learn models for SHAP compatibility.
    """

    def __init__(self, model: Any, device: str = "cpu", target_class: Optional[int] = None):
        self.model = model
        self.device = device
        self.target_class = target_class

        if isinstance(self.model, nn.Module):
            self.model.eval().to(self.device)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """
        Wrapper function returning prediction probabilities array of shape (N, num_classes).

        Parameters
        ----------
        x : np.ndarray

        Returns
        -------
        np.ndarray
            Probabilities matrix.
        """
        x_np = to_numpy(x)
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)

        if isinstance(self.model, nn.Module):
            with torch.no_grad():
                t_in = torch.tensor(x_np, dtype=torch.float32, device=self.device)
                if hasattr(self.model, "forward") and "return_probabilities" in self.model.forward.__code__.co_varnames:
                    _, probs = self.model(t_in, return_probabilities=True)
                else:
                    outputs = self.model(t_in)
                    if isinstance(outputs, (tuple, list)):
                        outputs = outputs[0]
                    if outputs.ndim == 2 and outputs.shape[1] > 1:
                        probs = torch.softmax(outputs, dim=-1)
                    else:
                        p = torch.sigmoid(outputs).view(-1, 1)
                        probs = torch.cat([1.0 - p, p], dim=1)
                return probs.cpu().numpy()

        elif hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(x_np)
            return np.asarray(probs)

        elif hasattr(self.model, "predict"):
            preds = self.model.predict(x_np)
            preds_np = np.asarray(preds)
            if preds_np.ndim == 1:
                p = (preds_np > 0.5).astype(np.float32)
                return np.column_stack([1.0 - p, p])
            return preds_np

        elif callable(self.model):
            res = self.model(x_np)
            return np.asarray(res)

        raise TypeError(f"Unsupported model type '{type(self.model).__name__}' for SHAPModelWrapper.")

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Wrapper function returning discrete class prediction labels."""
        probs = self.predict_proba(x)
        if probs.ndim == 2:
            return np.argmax(probs, axis=1)
        return (probs >= 0.5).astype(int)

    def get_predict_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        """Returns callable prediction function for SHAP KernelExplainer."""
        if self.target_class is not None:
            def single_class_fn(x: np.ndarray) -> np.ndarray:
                probs = self.predict_proba(x)
                if probs.ndim == 2 and probs.shape[1] > self.target_class:
                    return probs[:, self.target_class]
                return probs.flatten()
            return single_class_fn
        return self.predict_proba
