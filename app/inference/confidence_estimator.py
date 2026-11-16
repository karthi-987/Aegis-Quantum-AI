"""
Confidence Estimator Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Multi-Metric Uncertainty & Confidence Estimation:
Quantifies model prediction certainty via Maximum Softmax Probability (MSP),
normalized Shannon entropy, and margin confidence (gap between top-2 classes).
"""

from typing import Dict, Any, List, Union
import numpy as np
import torch


class ConfidenceEstimator:
    """
    Computes multi-metric uncertainty & confidence metrics for model predictions.
    """

    def __init__(self, high_threshold: float = 0.85, medium_threshold: float = 0.60) -> None:
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def compute_single(self, probabilities: Union[np.ndarray, torch.Tensor]) -> Dict[str, Any]:
        """
        Computes confidence metrics for a single 1D probability distribution.

        Parameters
        ----------
        probabilities : Union[np.ndarray, torch.Tensor]
            1D array of class probabilities summing to 1.0.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing max_softmax, entropy, margin, and confidence_level.
        """
        if isinstance(probabilities, torch.Tensor):
            probs = probabilities.detach().cpu().numpy()
        else:
            probs = np.array(probabilities, dtype=np.float32)

        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / np.sum(probs)  # Ensure exact normalization

        # Maximum Softmax Probability (MSP)
        max_prob = float(np.max(probs))

        # Normalized Shannon Entropy
        num_classes = len(probs)
        if num_classes > 1:
            raw_entropy = -float(np.sum(probs * np.log2(probs)))
            max_possible_entropy = np.log2(num_classes)
            normalized_entropy = float(raw_entropy / max_possible_entropy)
        else:
            normalized_entropy = 0.0

        # Margin Confidence (Top1 - Top2)
        sorted_probs = np.sort(probs)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1]) if num_classes > 1 else max_prob

        # Categorical Level
        if max_prob >= self.high_threshold:
            level = "High"
        elif max_prob >= self.medium_threshold:
            level = "Medium"
        else:
            level = "Low"

        return {
            "max_softmax": round(max_prob, 4),
            "entropy": round(normalized_entropy, 4),
            "margin": round(margin, 4),
            "confidence_level": level,
        }

    def compute_batch(self, batch_probabilities: Union[np.ndarray, torch.Tensor]) -> List[Dict[str, Any]]:
        """
        Computes confidence metrics for a 2D batch of probability distributions.
        """
        if isinstance(batch_probabilities, torch.Tensor):
            batch_probs = batch_probabilities.detach().cpu().numpy()
        else:
            batch_probs = np.array(batch_probabilities, dtype=np.float32)

        return [self.compute_single(p) for p in batch_probs]
