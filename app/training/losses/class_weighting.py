"""
Class Weighting Calculator for Aegis Quantum AI (Task 4.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
How Automatic Class Weighting Improves Intrusion Detection on Imbalanced Datasets:
Cybersecurity datasets (e.g. NSL-KDD, CICIDS2017, UNSW-NB15) contain >95% benign network traffic records and <1% rare
attack vectors (U2R, R2L, zero-day exploits).
Standard unweighted cross entropy loss causes models to collapse into predicting the majority class.
Automatic class weighting assigns higher loss penalties to misclassifications of rare threat classes:
1. Balanced: W_c = N_total / (C * N_c)
2. Inverse Frequency: W_c = 1 / N_c (normalized)
3. Effective Samples: W_c = (1 - beta) / (1 - beta^{N_c})
"""

from typing import Dict, Any, List, Optional, Union
import numpy as np
import torch
from app.core.logging import logger


class ClassWeightCalculator:
    """
    Automatic Class Weighting Calculator.

    Computes class weights from label sequences using Balanced, Inverse Frequency, or Effective Number of Samples methods.
    """

    ALLOWED_METHODS = {"balanced", "inverse_frequency", "effective_samples"}

    @classmethod
    def compute_class_weights(
        cls,
        labels: Union[np.ndarray, torch.Tensor, List[int]],
        num_classes: int,
        method: str = "balanced",
        beta: float = 0.999,
        device: Union[str, torch.device] = "cpu",
    ) -> torch.Tensor:
        """
        Computes PyTorch class weights tensor.

        Parameters
        ----------
        labels : Union[np.ndarray, torch.Tensor, List[int]]
            Target labels array or tensor.
        num_classes : int
            Total number of target classes.
        method : str, default='balanced'
            Weighting method ('balanced', 'inverse_frequency', 'effective_samples').
        beta : float, default=0.999
            Hyperparameter for 'effective_samples' method.
        device : Union[str, torch.device], default='cpu'
            Target PyTorch device for returned weights tensor.

        Returns
        -------
        torch.Tensor
            Float32 tensor of shape (num_classes,) containing normalized weights.
        """
        method_clean = method.strip().lower()
        if method_clean not in cls.ALLOWED_METHODS:
            raise ValueError(
                f"Unsupported class weighting method '{method}'. Allowed: {sorted(list(cls.ALLOWED_METHODS))}."
            )

        if isinstance(labels, torch.Tensor):
            labels_np = labels.cpu().numpy()
        elif isinstance(labels, list):
            labels_np = np.array(labels)
        else:
            labels_np = np.array(labels)

        labels_np = labels_np.astype(int)
        total_samples = len(labels_np)

        if total_samples == 0:
            raise ValueError("Cannot calculate class weights for empty labels list.")

        unique_classes, counts = np.unique(labels_np, return_counts=True)
        counts_dict = {int(cls_id): int(cnt) for cls_id, cnt in zip(unique_classes, counts)}

        weights = np.zeros(num_classes, dtype=np.float32)

        for c in range(num_classes):
            cnt = counts_dict.get(c, 0)
            if cnt == 0:
                # If a class is missing in this split, set fallback weight
                weights[c] = 1.0
                continue

            if method_clean == "balanced":
                weights[c] = total_samples / (num_classes * cnt)
            elif method_clean == "inverse_frequency":
                weights[c] = 1.0 / cnt
            elif method_clean == "effective_samples":
                effective_num = 1.0 - np.power(beta, cnt)
                weights[c] = (1.0 - beta) / max(effective_num, 1e-8)

        # Normalize weights so their mean equals 1.0
        weights_mean = np.mean(weights)
        if weights_mean > 0:
            weights = weights / weights_mean

        weights_tensor = torch.from_numpy(weights).to(dtype=torch.float32, device=device)
        logger.debug(
            f"[ClassWeightCalculator] Calculated '{method_clean}' class weights for {num_classes} classes: "
            f"{weights.round(4).tolist()}"
        )
        return weights_tensor
