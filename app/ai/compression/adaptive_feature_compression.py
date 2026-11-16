"""
Adaptive Feature Compression (AFC) Module for Aegis Quantum AI.

RESEARCH CONTRIBUTION & ARCHITECTURAL ROLE:
---------------------------------------------
1. Quantum Bottleneck & NISQ Constraints:
   Modern Transformer models produce high-dimensional contextual embeddings (e.g., 128, 256, 512 dimensions).
   However, current Noisy Intermediate-Scale Quantum (NISQ) devices operate with limited qubit counts
   (e.g., 8 to 20 qubits). Directly mapping a 128-dimensional vector into a Quantum Feature Encoder (QFE)
   would require deep quantum circuits with hundreds of multi-qubit entangling gates, inducing severe
   quantum decoherence, gate noise, and barren plateau optimization problems.

2. Role of Feature Attention:
   The FeatureAttention layer acts as an adaptive informational filter. It applies a learnable gated
   mask in [0, 1]^D over the Transformer feature dimension, dynamically emphasizing high-priority
   cybersecurity threat indicators (e.g., packet header anomalies, cryptographic entropy shifts)
   while dampening uninformative background noise.

3. Role of Adaptive Compression & Residual Skip Connections:
   AFC projects high-dimensional contextual embeddings down to a compact latent vector (e.g., 128 → 64 or 8)
   while preserving maximum Mutual Information. The optional residual projection shortcut allows
   uncompressed information to bypass non-linear bottlenecks, stabilizing gradient flow during joint
   classical-quantum training.

4. Compression Confidence Estimator:
   Computes a real-time confidence score in [0.0, 1.0] indicating the proportion of essential threat
   signal retained after compression. This score is persisted in reports and rendered in the user dashboard.

Pipeline:
    Input Transformer Features (B, S, input_dim)
        ↓
    Feature Attention Layer (learnable gating mask)
        ↓
    Adaptive Compression Projection MLP (input_dim → hidden_dim → compressed_dim)
        ↓
    Residual Projection Skip Connection (input_dim → compressed_dim) [Optional]
        ↓
    Layer Normalization
        ↓
    Compression Confidence Estimator (uncompressed vs compressed)
        ↓
    Compressed Latent Features (B, S, compressed_dim) + (Optional Attention Map, Confidence Score)
"""

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn

from app.ai.compression.feature_attention import FeatureAttention
from app.ai.compression.compression_utils import (
    CompressionConfidenceEstimator,
    validate_compression_dimensions,
)
from app.core.logging import logger


class AdaptiveFeatureCompression(nn.Module):
    """
    Adaptive Feature Compression (AFC) Module.

    Compresses high-dimensional Transformer representations into compact latent vectors
    optimized for quantum feature encoding while preserving essential threat signals.

    Parameters
    ----------
    input_dim : int, default=128
        Input feature dimension from Transformer encoder.
    compressed_dim : int, default=64
        Output compressed feature dimension (must be < input_dim).
    hidden_dim : Optional[int], default=None
        Hidden dimension of the compression MLP. Defaults to (input_dim + compressed_dim) // 2.
    dropout : float, default=0.1
        Dropout probability.
    use_residual : bool, default=True
        If True, includes a linear residual projection shortcut from input_dim to compressed_dim.
    return_attention : bool, default=False
        Default setting for returning attention weights in forward().
    return_confidence : bool, default=False
        Default setting for returning compression confidence score in forward().

    Raises
    ------
    ValueError
        If input_dim <= 0, compressed_dim <= 0, compressed_dim >= input_dim, or dropout outside [0.0, 1.0].
    """

    def __init__(
        self,
        input_dim: int = 128,
        compressed_dim: int = 64,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        use_residual: bool = True,
        return_attention: bool = False,
        return_confidence: bool = False,
    ) -> None:
        super().__init__()

        # Validate dimensions
        validate_compression_dimensions(input_dim, compressed_dim)

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(
                f"dropout must be a float between 0.0 and 1.0, got {dropout}."
            )

        if hidden_dim is None:
            hidden_dim = max((input_dim + compressed_dim) // 2, compressed_dim)

        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(
                f"hidden_dim must be a positive integer, got {hidden_dim}."
            )

        self.input_dim = input_dim
        self.compressed_dim = compressed_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = float(dropout)
        self.use_residual = use_residual
        self.default_return_attention = return_attention
        self.default_return_confidence = return_confidence

        # Module 1: Feature Attention Layer
        self.feature_attention = FeatureAttention(
            embedding_dim=input_dim, dropout=dropout
        )

        # Module 2: Adaptive Compression Projection MLP
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.norm_mid = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, compressed_dim)

        # Module 3: Residual Projection (input_dim → compressed_dim)
        if use_residual:
            self.residual_proj = nn.Linear(input_dim, compressed_dim)

        self.norm_out = nn.LayerNorm(compressed_dim)

        # Module 4: Compression Confidence Estimator
        self.confidence_estimator = CompressionConfidenceEstimator(
            input_dim=input_dim, compressed_dim=compressed_dim
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: Optional[bool] = None,
        return_confidence: Optional[bool] = None,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
    ]:
        """
        Forward pass for Adaptive Feature Compression.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, input_dim) or (batch_size, input_dim).
            If 2D, it is automatically unsqueezed to 3D.
        return_attention : Optional[bool], default=None
            Overrides instance setting if specified.
        return_confidence : Optional[bool], default=None
            Overrides instance setting if specified.

        Returns
        -------
        Union[torch.Tensor, Tuple[...]]
            - Compressed features tensor of shape (batch_size, seq_len, compressed_dim).
            - (Optional) Attention weights of shape (batch_size, seq_len, input_dim).
            - (Optional) Confidence score tensor of shape (batch_size, 1).
        """
        ret_attn = (
            return_attention
            if return_attention is not None
            else self.default_return_attention
        )
        ret_conf = (
            return_confidence
            if return_confidence is not None
            else self.default_return_confidence
        )

        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"Expected input x to be a torch.Tensor, got {type(x).__name__}."
            )

        # Handle 2D tensor (batch_size, input_dim) by unsqueezing sequence dimension to (batch_size, 1, input_dim)
        if x.dim() == 2:
            x = x.unsqueeze(1)

        if x.dim() != 3:
            raise ValueError(
                f"Expected input tensor to be 2D (batch_size, input_dim) or 3D (batch_size, seq_len, input_dim), "
                f"got shape {tuple(x.shape)} ({x.dim()}D)."
            )

        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected input_dim={self.input_dim}, "
                f"got {x.shape[-1]} (input shape: {tuple(x.shape)})."
            )

        # Step 1: Feature Attention Layer
        weighted_x, attn_weights = self.feature_attention(x)

        # Step 2: Compression MLP
        comp = self.fc1(weighted_x)
        comp = self.norm_mid(comp)
        comp = self.activation(comp)
        comp = self.dropout(comp)
        comp = self.fc2(comp)

        # Step 3: Residual Compression Connection
        if self.use_residual:
            res = self.residual_proj(x)
            comp = comp + res

        compressed_output = self.norm_out(comp)

        # Step 4: Confidence Score Estimation
        confidence_score = self.confidence_estimator(x, compressed_output)

        if ret_attn and ret_conf:
            return compressed_output, attn_weights, confidence_score
        elif ret_attn:
            return compressed_output, attn_weights
        elif ret_conf:
            return compressed_output, confidence_score

        return compressed_output

    def __repr__(self) -> str:
        return (
            f"AdaptiveFeatureCompression("
            f"input_dim={self.input_dim}, "
            f"compressed_dim={self.compressed_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"use_residual={self.use_residual}, "
            f"dropout={self.dropout_rate}"
            f")"
        )
