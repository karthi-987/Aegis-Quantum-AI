"""
Threat Attention Refinement (TAR) Module for Aegis Quantum AI (Task 3.7).

RESEARCH CONTRIBUTION & ARCHITECTURAL MOTIVATION:
--------------------------------------------------
1. Why Second-Stage Attention Improves Cyber Threat Prediction:
   First-stage Transformer self-attention operates on raw input sequences to capture token-to-token dependencies.
   However, after passing through Adaptive Feature Compression, Quantum Feature Encoding (VQC Hilbert space rotation),
   and Residual Hybrid Fusion, the resulting features are a hybrid mixture of classical contextual representations
   and quantum expectation values. A second-stage, domain-specific Threat Attention Refinement (TAR) module
   focuses specifically on identifying and amplifying the most salient threat-relevant dimensions in this hybrid
   latent space right before downstream classification.

2. Difference Between Transformer Attention and Threat Attention Refinement:
   Transformer self-attention calculates token-to-token interaction matrices A = Softmax(QK^T / sqrt(d_k)).
   TAR, on the other hand, performs feature-dimension-level multi-head refinement directly across channel dimensions D,
   enforcing a Softmax probability distribution ∑ a_d = 1.0 per sequence element/sample to identify dominant
   threat signature signals.

3. How TAR Suppresses Noisy Hybrid Features:
   Because NISQ quantum expectation measurements can retain stochastic noise or uninformative interference, TAR acts
   as a dynamic sparsity filter. By applying a Softmax probability distribution across feature dimensions, it
   exponentially suppresses low-probability noise channels while amplifying high-confidence threat features.

4. Why Attention Entropy Functions as an Interpretability Metric:
   Attention entropy H(a) = -∑ a_d log2(a_d + ε) measures the dispersion of attention across threat features.
   Low entropy H(a) → 0 indicates highly focused, deterministic threat detection (the model is pinpointing a
   specific attack vector like SQLi or DDoS). High entropy H(a) → log2(D) indicates broad, uncertain feature
   activation typical of benign baseline traffic or ambiguous noise.

Pipeline:
    Fused Hybrid Features (B, ..., input_dim)
        ↓
    Multi-Head Threat Attention (Gated Softmax over head_dim channels)
        ↓
    Residual Addition & LayerNorm
        ↓
    Feed-Forward Refinement Network (Linear → GELU → Dropout → Linear)
        ↓
    LayerNorm
        ↓
    Threat Metrics Calculator (Entropy, Max Score, Ranking, Confidence)
        ↓
    Refined Threat Features (B, ..., input_dim) + Optional (Attention Weights, Threat Metrics Dict)
"""

from typing import Dict, Any, Optional, Tuple, Union
import torch
import torch.nn as nn

from app.ai.attention.attention_utils import (
    ContextRefinementBlock,
    ThreatMetricsCalculator,
)
from app.core.logging import logger


class ThreatAttentionRefinement(nn.Module):
    """
    Threat Attention Refinement (TAR) Module.

    Refines hybrid classical-quantum feature representations by amplifying dominant threat
    channels and suppressing background noise using multi-head Softmax attention.

    Parameters
    ----------
    input_dim : int, default=64
        Feature dimension D (must be positive integer and divisible by num_heads).
    num_heads : int, default=4
        Number of attention heads.
    ffn_hidden_dim : Optional[int], default=None
        Hidden dimension of refinement FFN. Defaults to 2 * input_dim.
    dropout : float, default=0.1
        Dropout probability.
    use_residual : bool, default=True
        If True, includes residual skip connections around attention and FFN.
    return_attention : bool, default=False
        Default setting for returning attention weights in forward().
    return_metrics : bool, default=False
        Default setting for returning threat metrics dict in forward().

    Raises
    ------
    ValueError
        If input_dim <= 0, num_heads <= 0, input_dim % num_heads != 0, or dropout outside [0.0, 1.0].
    """

    def __init__(
        self,
        input_dim: int = 64,
        num_heads: int = 4,
        ffn_hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        use_residual: bool = True,
        return_attention: bool = False,
        return_metrics: bool = False,
    ) -> None:
        super().__init__()

        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}.")

        if not isinstance(num_heads, int) or num_heads <= 0:
            raise ValueError(f"num_heads must be a positive integer, got {num_heads}.")

        if input_dim % num_heads != 0:
            raise ValueError(
                f"input_dim ({input_dim}) must be divisible by num_heads ({num_heads})."
            )

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(f"dropout must be a float between 0.0 and 1.0, got {dropout}.")

        self.input_dim = input_dim
        self.num_heads = num_heads
        self.ffn_hidden_dim = ffn_hidden_dim or (2 * input_dim)
        self.dropout_rate = float(dropout)
        self.use_residual = use_residual
        self.default_return_attention = return_attention
        self.default_return_metrics = return_metrics

        # Context Refinement Block
        self.refinement_block = ContextRefinementBlock(
            input_dim=input_dim,
            num_heads=num_heads,
            ffn_hidden_dim=self.ffn_hidden_dim,
            dropout=dropout,
            use_residual=use_residual,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: Optional[bool] = None,
        return_metrics: Optional[bool] = None,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, Dict[str, Any]],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]],
    ]:
        """
        Forward pass for Threat Attention Refinement.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (B, S, input_dim) or (B, input_dim).
        return_attention : Optional[bool], default=None
            Overrides instance setting if specified.
        return_metrics : Optional[bool], default=None
            Overrides instance setting if specified.

        Returns
        -------
        Union[torch.Tensor, Tuple[...]]
            - Refined threat feature tensor of shape (B, S, input_dim) or (B, input_dim).
            - (Optional) Attention weights tensor of shape matching x.
            - (Optional) Threat metrics dictionary.
        """
        ret_attn = return_attention if return_attention is not None else self.default_return_attention
        ret_met = return_metrics if return_metrics is not None else self.default_return_metrics

        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected input x to be torch.Tensor, got {type(x).__name__}.")

        is_2d = x.dim() == 2
        if is_2d:
            x_in = x.unsqueeze(1)
        elif x.dim() == 3:
            x_in = x
        else:
            raise ValueError(
                f"Expected 2D (B, input_dim) or 3D (B, S, input_dim) tensor, got shape {tuple(x.shape)} ({x.dim()}D)."
            )

        if x_in.shape[-1] != self.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected input_dim={self.input_dim}, got {x_in.shape[-1]}."
            )

        # Step 1: Execute Context Refinement Block
        refined_out, attn_weights = self.refinement_block(x_in)

        if is_2d:
            refined_out = refined_out.squeeze(1)
            attn_weights = attn_weights.squeeze(1)

        # Step 2: Compute Threat Importance Metrics
        metrics = ThreatMetricsCalculator.calculate_metrics(attn_weights)

        if ret_attn and ret_met:
            return refined_out, attn_weights, metrics
        elif ret_attn:
            return refined_out, attn_weights
        elif ret_met:
            return refined_out, metrics

        return refined_out

    def __repr__(self) -> str:
        return (
            f"ThreatAttentionRefinement("
            f"input_dim={self.input_dim}, "
            f"num_heads={self.num_heads}, "
            f"use_residual={self.use_residual}"
            f")"
        )
