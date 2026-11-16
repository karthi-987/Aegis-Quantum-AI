"""
Output Postprocessing Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Production Output Postprocessing:
Converts raw model logits into class probabilities, extracts predicted threat index,
maps threat class index to human-readable label, attaches confidence metrics,
and compiles the standardized production JSON response.
"""

from typing import Dict, Any, List, Optional, Union
import numpy as np
import torch

from app.inference.confidence_estimator import ConfidenceEstimator


# Standard NSL-KDD 5-class threat categories
DEFAULT_THREAT_LABELS = ["Normal", "DoS", "Probe", "R2L", "U2R"]


class OutputPostprocessor:
    """
    Postprocesses model logits into production prediction dictionaries.

    Parameters
    ----------
    class_labels : Optional[List[str]], default=None
        Human-readable threat category names. Defaults to standard 5 NSL-KDD classes.
    """

    def __init__(self, class_labels: Optional[List[str]] = None) -> None:
        self.class_labels = class_labels or DEFAULT_THREAT_LABELS
        self.confidence_estimator = ConfidenceEstimator()

    def logits_to_probabilities(self, logits: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        """
        Applies Softmax activation to raw logits.
        """
        if isinstance(logits, torch.Tensor):
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        else:
            exp_x = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probs = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return probs

    def postprocess_single(
        self,
        logits_or_probs: Union[torch.Tensor, np.ndarray],
        is_logits: bool = True,
        latency_ms: float = 0.0,
        device_str: str = "cpu",
        model_version: str = "v1.0",
    ) -> Dict[str, Any]:
        """
        Postprocesses a single instance output.

        Parameters
        ----------
        logits_or_probs : Union[torch.Tensor, np.ndarray]
            1D vector of logits or probabilities.
        is_logits : bool, default=True
            Whether input represents raw logits (requires Softmax).
        latency_ms : float, default=0.0
            Inference wall-clock latency in milliseconds.
        device_str : str, default='cpu'
            Execution compute device.
        model_version : str, default='v1.0'
            Model version string.

        Returns
        -------
        Dict[str, Any]
            Standardized production prediction dictionary.
        """
        if isinstance(logits_or_probs, torch.Tensor):
            arr = logits_or_probs.detach().cpu().numpy()
        else:
            arr = np.array(logits_or_probs, dtype=np.float32)

        if arr.ndim > 1:
            arr = arr.squeeze(0)

        probs = self.logits_to_probabilities(arr) if is_logits else arr
        pred_class = int(np.argmax(probs))
        label_str = self.class_labels[pred_class] if pred_class < len(self.class_labels) else f"Class_{pred_class}"

        conf_metrics = self.confidence_estimator.compute_single(probs)
        confidence_val = float(probs[pred_class])

        return {
            "prediction": pred_class,
            "label": label_str,
            "confidence": round(confidence_val, 4),
            "probabilities": [round(float(p), 6) for p in probs],
            "confidence_metrics": conf_metrics,
            "latency_ms": round(float(latency_ms), 3),
            "device": str(device_str),
            "model_version": str(model_version),
        }

    def postprocess_batch(
        self,
        batch_logits_or_probs: Union[torch.Tensor, np.ndarray],
        is_logits: bool = True,
        latency_ms: float = 0.0,
        device_str: str = "cpu",
        model_version: str = "v1.0",
    ) -> List[Dict[str, Any]]:
        """
        Postprocesses a 2D batch of logits or probabilities.
        """
        if isinstance(batch_logits_or_probs, torch.Tensor):
            batch_arr = batch_logits_or_probs.detach().cpu().numpy()
        else:
            batch_arr = np.array(batch_logits_or_probs, dtype=np.float32)

        if batch_arr.ndim == 1:
            batch_arr = batch_arr.reshape(1, -1)

        batch_probs = self.logits_to_probabilities(batch_arr) if is_logits else batch_arr
        per_sample_latency = latency_ms / max(len(batch_probs), 1)

        results = []
        for probs in batch_probs:
            res = self.postprocess_single(
                probs,
                is_logits=False,
                latency_ms=per_sample_latency,
                device_str=device_str,
                model_version=model_version,
            )
            results.append(res)

        return results
