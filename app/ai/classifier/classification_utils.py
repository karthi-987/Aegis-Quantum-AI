"""
Classification Utilities and Prediction Metadata Builder for Aegis Quantum AI (Task 3.8).

Constructs structured prediction metadata containing timestamps, top-K rankings, and UUIDs.
"""

from datetime import datetime, timezone
import uuid
from typing import Dict, Any, List, Optional
import torch

from app.ai.classifier.confidence_estimator import ConfidenceEstimator


class PredictionMetadataBuilder:
    """
    Prediction Metadata Builder.

    Formats threat predictions into standardized metadata records suitable for SOC integration and dashboards.
    """

    @staticmethod
    def build_metadata(
        logits: torch.Tensor,
        probabilities: torch.Tensor,
        inference_time_ms: float,
        model_version: str = "v1.0-Research",
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Builds threat prediction metadata dictionary.

        Parameters
        ----------
        logits : torch.Tensor
            Logits tensor of shape (B, num_classes) or (num_classes,).
        probabilities : torch.Tensor
            Softmax probabilities tensor of shape (B, num_classes) or (num_classes,).
        inference_time_ms : float
            Elapsed inference duration in milliseconds.
        model_version : str, default='v1.0-Research'
            Model version tag.
        top_k : int, default=3
            Number of top predictions to record.

        Returns
        -------
        Dict[str, Any]
            Prediction metadata dictionary.
        """
        conf_metrics = ConfidenceEstimator.estimate_confidence(logits, probabilities)

        with torch.no_grad():
            probs = probabilities if probabilities.dim() == 1 else probabilities.mean(dim=0)
            num_classes = probs.shape[-1]
            k_val = min(top_k, num_classes)

            top_values, top_indices = torch.topk(probs, k=k_val)

            top_predictions = [
                {
                    "class": int(top_indices[i].item()),
                    "probability": round(float(top_values[i].item()), 4),
                }
                for i in range(k_val)
            ]

            logits_list = (
                logits.detach().cpu().tolist()
                if logits.dim() == 1
                else logits.detach().cpu().mean(dim=0).tolist()
            )
            logits_rounded = [round(float(val), 4) for val in logits_list]

            now_iso = datetime.now(timezone.utc).isoformat()
            pred_id = f"pred-{uuid.uuid4().hex[:12]}"

            return {
                "predicted_class": conf_metrics["predicted_class"],
                "prediction_probability": conf_metrics["max_probability"],
                "confidence": conf_metrics["prediction_confidence"],
                "confidence_level": conf_metrics["confidence_level"],
                "entropy": conf_metrics["entropy"],
                "normalized_entropy": conf_metrics["normalized_entropy"],
                "margin_score": conf_metrics["margin_score"],
                "risk_score": conf_metrics["risk_score"],
                "reliability_indicator": conf_metrics["reliability_indicator"],
                "top_3_predictions": top_predictions,
                "logits": logits_rounded,
                "inference_timestamp": now_iso,
                "inference_time_ms": round(inference_time_ms, 2),
                "model_version": model_version,
                "prediction_id": pred_id,
            }
