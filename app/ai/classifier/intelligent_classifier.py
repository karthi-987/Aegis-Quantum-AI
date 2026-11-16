"""
Intelligent Threat Classification Head (ITCH) for Aegis Quantum AI (Task 3.8).

RESEARCH CONTRIBUTION & ARCHITECTURAL MOTIVATION:
--------------------------------------------------
1. Why Confidence Estimation is Crucial in Cybersecurity:
   In automated cybersecurity threat response (e.g. SIEM/SOAR triggers, IP blocking, payload isolation),
   acting on false positives can block critical enterprise business traffic or trigger catastrophic self-inflicted
   outages. Confidence estimation provides a numerical reliability boundary: high-confidence predictions (>0.85)
   can trigger automated zero-touch containment, while low-confidence predictions (<0.60) are safely routed to
   Tier-2 Security Operations Center (SOC) analysts for human-in-the-loop review.

2. Difference Between Softmax Probability and Calibrated Confidence:
   Raw Softmax probabilities P_i = exp(z_i) / ∑ exp(z_j) suffer from overconfidence in deep neural networks when
   encountering out-of-distribution (OOD) samples or adversarial noise. Calibrated Confidence incorporates both the
   margin score (P_top1 - P_top2) and normalized inverse Shannon entropy (1 - H(P) / log2(C)), representing true
   calibrated model certainty rather than raw uncalibrated Softmax peaks.

3. How Entropy Measures Prediction Uncertainty:
   Prediction entropy H(P) = -∑ P_i log2(P_i + ε) quantifies predictive ambiguity. If all probability mass is
   concentrated on one class (e.g. P = [1.0, 0.0, 0.0]), H(P) = 0 bits (zero uncertainty, maximum confidence).
   If probabilities are uniformly split across classes (e.g. P = [0.33, 0.33, 0.33]), H(P) = log2(C) bits
   (maximum uncertainty, zero confidence).

4. Trust Improvement in AI-Assisted Threat Detection:
   Uncertainty estimation converts opaque black-box deep learning output into trustworthy, interpretable decision
   boundaries. Security engineers can set risk thresholds, audit model drift, and prevent silent failures when
   encountering novel zero-day malware variants.

Pipeline:
    Threat Refined Features (B, ..., input_dim)
        ↓
    Mean Pooling Across Sequence (if 3D) -> (B, input_dim)
        ↓
    LayerNorm(input_dim)
        ↓
    Linear(input_dim → hidden_dim)
        ↓
    GELU Activation
        ↓
    Dropout
        ↓
    Linear(hidden_dim → num_classes)
        ↓
    Output Logits (B, num_classes)
        ↓
    Softmax Probabilities + Confidence Estimator & Metadata Generator
"""

import time
from typing import Dict, Any, Optional, Tuple, Union
import torch
import torch.nn as nn

from app.ai.classifier.confidence_estimator import ConfidenceEstimator
from app.ai.classifier.classification_utils import PredictionMetadataBuilder
from app.core.logging import logger


class IntelligentThreatClassifier(nn.Module):
    """
    Intelligent Threat Classification Head (ITCH).

    Multi-layer classification network producing raw logits, Softmax probabilities, calibrated confidence,
    prediction entropy, and structured SOC metadata.

    Parameters
    ----------
    input_dim : int, default=64
        Input feature dimension D.
    hidden_dim : int, default=128
        Hidden layer dimension.
    num_classes : int, default=5
        Number of output threat classes.
    dropout : float, default=0.1
        Dropout probability.
    return_probabilities : bool, default=False
        Default setting for returning probabilities tensor in forward().
    return_metadata : bool, default=False
        Default setting for returning prediction metadata dict in forward().
    model_version : str, default='v1.0-Research'
        Model version identifier string.

    Raises
    ------
    ValueError
        If input_dim <= 0, hidden_dim <= 0, num_classes <= 0, or dropout outside [0.0, 1.0].
    """

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 128,
        num_classes: int = 5,
        dropout: float = 0.1,
        return_probabilities: bool = False,
        return_metadata: bool = False,
        model_version: str = "v1.0-Research",
    ) -> None:
        super().__init__()

        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}.")

        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be a positive integer, got {hidden_dim}.")

        if not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError(f"num_classes must be a positive integer, got {num_classes}.")

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(f"dropout must be a float between 0.0 and 1.0, got {dropout}.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_rate = float(dropout)
        self.default_return_probabilities = return_probabilities
        self.default_return_metadata = return_metadata
        self.model_version = model_version

        # Classification MLP
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_probabilities: Optional[bool] = None,
        return_metadata: Optional[bool] = None,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, Dict[str, Any]],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]],
    ]:
        """
        Forward pass for Intelligent Threat Classifier.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (B, S, input_dim) or (B, input_dim).
        return_probabilities : Optional[bool], default=None
            Overrides instance setting if specified.
        return_metadata : Optional[bool], default=None
            Overrides instance setting if specified.

        Returns
        -------
        Union[torch.Tensor, Tuple[...]]
            - Output logits tensor of shape (B, num_classes).
            - (Optional) Softmax probabilities tensor of shape (B, num_classes).
            - (Optional) Prediction metadata dictionary.

        Raises
        ------
        TypeError
            If x is not a PyTorch Tensor.
        ValueError
            If feature dimensions or tensor ranks are invalid.
        """
        t_start = time.perf_counter()

        ret_probs = return_probabilities if return_probabilities is not None else self.default_return_probabilities
        ret_meta = return_metadata if return_metadata is not None else self.default_return_metadata

        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected input x to be torch.Tensor, got {type(x).__name__}.")

        if x.dim() == 3:
            # Mean pooling across sequence dimension S -> (B, input_dim)
            x_pooled = x.mean(dim=1)
        elif x.dim() == 2:
            x_pooled = x
        else:
            raise ValueError(
                f"Expected 2D (B, input_dim) or 3D (B, S, input_dim) tensor, got shape {tuple(x.shape)} ({x.dim()}D)."
            )

        if x_pooled.shape[-1] != self.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected input_dim={self.input_dim}, got {x_pooled.shape[-1]}."
            )

        # Step 1: Forward MLP classification
        logits = self.classifier(x_pooled)  # (B, num_classes)

        # Step 2: Softmax Probabilities
        probabilities = torch.softmax(logits, dim=-1)

        elapsed_ms = (time.perf_counter() - t_start) * 1000

        # Step 3: Build prediction metadata
        metadata = PredictionMetadataBuilder.build_metadata(
            logits=logits,
            probabilities=probabilities,
            inference_time_ms=elapsed_ms,
            model_version=self.model_version,
            top_k=3,
        )

        logger.debug(
            f"[IntelligentThreatClassifier] Classified batch_size={logits.shape[0]} "
            f"| top1_class={metadata['predicted_class']} | conf={metadata['confidence']} "
            f"| time={round(elapsed_ms, 2)}ms"
        )

        if ret_probs and ret_meta:
            return logits, probabilities, metadata
        elif ret_probs:
            return logits, probabilities
        elif ret_meta:
            return logits, metadata

        return logits

    def __repr__(self) -> str:
        return (
            f"IntelligentThreatClassifier("
            f"input_dim={self.input_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"num_classes={self.num_classes}"
            f")"
        )
