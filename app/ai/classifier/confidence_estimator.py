"""
Confidence Estimator for Aegis Quantum AI (Task 3.8).

Computes calibrated confidence, prediction entropy, margin scores, and uncertainty metrics.
"""

import math
from typing import Dict, Any, List
import torch


class ConfidenceEstimator:
    """
    Confidence and Uncertainty Estimator.

    Calculates threat prediction confidence, Shannon entropy, margin scores, and risk metrics.

    Mathematical Metrics:
    - Maximum Softmax Probability (MSP): P_max = max(P)
    - Margin Score: P_top1 - P_top2 (distance between top two predictions)
    - Shannon Entropy: H(P) = -∑ P_i log2(P_i + ε)
    - Normalized Entropy: H_norm(P) = H(P) / log2(C) ∈ [0.0, 1.0]
    - Prediction Confidence: P_max * (1.0 - H_norm(P))
    - Risk Score: 1.0 - Prediction Confidence
    - Confidence Level: 'HIGH' (≥ 0.85), 'MEDIUM' (≥ 0.60), 'LOW' (< 0.60)
    - Reliability Indicator: 'STABLE' (H_norm < 0.40) or 'UNSTABLE'
    """

    @staticmethod
    def estimate_confidence(
        logits: torch.Tensor,
        probabilities: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Computes prediction confidence and uncertainty metrics.

        Parameters
        ----------
        logits : torch.Tensor
            Logits tensor of shape (B, num_classes) or (num_classes,).
        probabilities : Optional[torch.Tensor], default=None
            Pre-computed Softmax probabilities. Computed automatically if None.

        Returns
        -------
        Dict[str, Any]
            Confidence metrics dictionary containing:
            - probabilities: torch.Tensor
            - predicted_class: int
            - max_probability: float
            - margin_score: float
            - entropy: float
            - normalized_entropy: float
            - prediction_confidence: float
            - confidence_level: str ('HIGH', 'MEDIUM', 'LOW')
            - risk_score: float
            - reliability_indicator: str ('STABLE', 'UNSTABLE')
        """
        with torch.no_grad():
            if probabilities is None:
                probs = torch.softmax(logits, dim=-1)
            else:
                probs = probabilities

            # Handle 1D or 2D tensors
            if probs.dim() == 1:
                probs_single = probs
            else:
                probs_single = probs.mean(dim=0)  # Average across batch for aggregate metrics

            num_classes = probs_single.shape[-1]
            eps = 1e-12

            # Sort probabilities descending
            sorted_probs, sorted_indices = torch.sort(probs_single, descending=True)
            top1_prob = float(sorted_probs[0].item())
            top2_prob = float(sorted_probs[1].item()) if num_classes > 1 else 0.0

            predicted_class = int(sorted_indices[0].item())
            margin_score = top1_prob - top2_prob

            # Shannon Entropy H(P) in bits
            entropy_val = float(-torch.sum(probs_single * torch.log2(probs_single + eps)).item())

            # Max entropy = log2(C)
            max_entropy = math.log2(num_classes) if num_classes > 1 else 1.0
            norm_entropy = float(min(1.0, max(0.0, entropy_val / max_entropy)))

            # Calibrated Confidence = P_max * (1.0 - H_norm)
            confidence = float(top1_prob * (1.0 - norm_entropy))
            risk_score = float(1.0 - confidence)

            # Categorical confidence level
            if confidence >= 0.85:
                conf_level = "HIGH"
            elif confidence >= 0.60:
                conf_level = "MEDIUM"
            else:
                conf_level = "LOW"

            reliability = "STABLE" if norm_entropy < 0.40 else "UNSTABLE"

            return {
                "probabilities": probs,
                "predicted_class": predicted_class,
                "max_probability": round(top1_prob, 4),
                "margin_score": round(margin_score, 4),
                "entropy": round(entropy_val, 4),
                "normalized_entropy": round(norm_entropy, 4),
                "prediction_confidence": round(confidence, 4),
                "confidence_level": conf_level,
                "risk_score": round(risk_score, 4),
                "reliability_indicator": reliability,
            }
