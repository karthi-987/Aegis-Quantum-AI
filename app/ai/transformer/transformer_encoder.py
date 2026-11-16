"""
Custom Transformer Encoder Module for Aegis Quantum AI.

Builds a specialized Transformer Encoder tailored for cybersecurity threat intelligence,
integrating Positional Encoding, Multi-Head Self-Attention, Position-wise Feed-Forward
Networks, and Threat Feature Enhancement (TFE).
"""

import time
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn

from app.ai.transformer.positional_encoding import PositionalEncoding
from app.ai.transformer.multihead_attention import MultiHeadSelfAttention
from app.ai.transformer.feed_forward import PositionwiseFeedForward
from app.ai.transformer.threat_feature_enhancement import ThreatFeatureEnhancement
from app.core.logging import logger


class TransformerEncoderLayer(nn.Module):
    """
    Single Custom Transformer Encoder Layer with Threat Feature Enhancement.

    Pipeline:
        Input (B, S, D)
            ↓
        Multi-Head Self-Attention
            ↓
        Residual Connection (+ input)
            ↓
        LayerNorm 1
            ↓
        Position-wise Feed-Forward Network
            ↓
        Residual Connection (+ post-attention output)
            ↓
        LayerNorm 2
            ↓
        Threat Feature Enhancement (TFE)
            ↓
        Enhanced Output Layer (B, S, D)

    Parameters
    ----------
    embedding_dim : int
        Dimension of feature embeddings.
    num_heads : int
        Number of attention heads.
    ffn_hidden_dim : Optional[int], default=None
        Hidden dimension of Feed-Forward Network. Defaults to 4 * embedding_dim.
    tfe_hidden_dim : Optional[int], default=None
        Hidden dimension of Threat Feature Enhancement module. Defaults to 2 * embedding_dim.
    dropout : float, default=0.1
        Dropout probability.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        ffn_hidden_dim: Optional[int] = None,
        tfe_hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads

        # Sub-modules
        self.self_attn = MultiHeadSelfAttention(
            embedding_dim=embedding_dim, num_heads=num_heads, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(normalized_shape=embedding_dim)

        self.ffn = PositionwiseFeedForward(
            embedding_dim=embedding_dim, ffn_hidden_dim=ffn_hidden_dim, dropout=dropout
        )
        self.norm2 = nn.LayerNorm(normalized_shape=embedding_dim)

        self.tfe = ThreatFeatureEnhancement(
            embedding_dim=embedding_dim, tfe_hidden_dim=tfe_hidden_dim, dropout=dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass for a single encoder layer.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, embedding_dim).
        mask : Optional[torch.Tensor], default=None
            Attention mask.
        return_attention_weights : bool, default=False
            If True, returns tuple (layer_output, attention_weights).

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        """
        # Step 1: Multi-Head Self-Attention + Residual + LayerNorm
        if return_attention_weights:
            attn_out, weights = self.self_attn(
                x, mask=mask, return_attention_weights=True
            )
        else:
            attn_out = self.self_attn(x, mask=mask, return_attention_weights=False)
            weights = None

        x = self.norm1(x + attn_out)

        # Step 2: Feed Forward Network + Residual + LayerNorm
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        # Step 3: Threat Feature Enhancement
        x = self.tfe(x)

        if return_attention_weights:
            return x, weights

        return x


class TransformerEncoder(nn.Module):
    """
    Complete Custom Transformer Encoder for Cybersecurity Threat Intelligence.

    Combines Positional Encoding and a stack of N TransformerEncoderLayers.

    Parameters
    ----------
    embedding_dim : int, default=128
        Dimension of feature embeddings (must be divisible by num_heads).
    num_heads : int, default=4
        Number of self-attention heads.
    num_layers : int, default=2
        Number of stacked encoder layers.
    ffn_hidden_dim : Optional[int], default=None
        Feed-forward network hidden dimension (defaults to 4 * embedding_dim).
    tfe_hidden_dim : Optional[int], default=None
        Threat feature enhancement hidden dimension (defaults to 2 * embedding_dim).
    dropout : float, default=0.1
        Dropout rate applied across all sub-modules.
    max_seq_len : int, default=5000
        Maximum sequence length supported by Positional Encoding.
    enable_logging : bool, default=False
        If True, outputs debug log entries for shapes and processing times.

    Raises
    ------
    ValueError
        If parameters are invalid or embedding_dim is not divisible by num_heads.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_hidden_dim: Optional[int] = None,
        tfe_hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        max_seq_len: int = 5000,
        enable_logging: bool = False,
    ) -> None:
        super().__init__()

        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError(
                f"num_layers must be a positive integer, got {num_layers}."
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout_rate = float(dropout)
        self.max_seq_len = max_seq_len
        self.enable_logging = enable_logging

        # Positional Encoding module
        self.pos_encoder = PositionalEncoding(
            embedding_dim=embedding_dim,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

        # Stack of N Encoder Layers
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    ffn_hidden_dim=ffn_hidden_dim,
                    tfe_hidden_dim=tfe_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Final Layer Normalization
        self.final_norm = nn.LayerNorm(normalized_shape=embedding_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """
        Forward pass for the Custom Transformer Encoder.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, embedding_dim) or (batch_size, embedding_dim).
            If 2D (batch_size, embedding_dim) is provided, it is automatically unsqueezed
            to (batch_size, 1, embedding_dim).
        mask : Optional[torch.Tensor], default=None
            Optional attention mask.
        return_attention_weights : bool, default=False
            If True, returns tuple (encoded_output, list_of_layer_attention_weights).

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]
            Output tensor of shape (batch_size, seq_len, embedding_dim).
        """
        t_start = time.perf_counter() if self.enable_logging else 0.0

        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"Expected input x to be a torch.Tensor, got {type(x).__name__}."
            )

        # Handle 2D input (batch_size, embedding_dim) by unsqueezing sequence dimension to (batch_size, 1, embedding_dim)
        if x.dim() == 2:
            x = x.unsqueeze(1)

        if x.dim() != 3:
            raise ValueError(
                f"Expected input tensor to be 2D (batch_size, embedding_dim) or 3D (batch_size, seq_len, embedding_dim), "
                f"got shape {tuple(x.shape)} ({x.dim()}D)."
            )

        batch_size, seq_len, feat_dim = x.shape

        if feat_dim != self.embedding_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected embedding_dim={self.embedding_dim}, "
                f"got {feat_dim} (input shape: {tuple(x.shape)})."
            )

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}."
            )

        # Step 1: Apply Positional Encoding
        out = self.pos_encoder(x)

        all_attention_weights: List[torch.Tensor] = []

        # Step 2: Pass through stacked Encoder Layers
        for layer in self.layers:
            if return_attention_weights:
                out, attn_weights = layer(
                    out, mask=mask, return_attention_weights=True
                )
                all_attention_weights.append(attn_weights)
            else:
                out = layer(out, mask=mask, return_attention_weights=False)

        # Step 3: Final Layer Normalization
        out = self.final_norm(out)

        if self.enable_logging:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            logger.debug(
                f"[TransformerEncoder] Forward pass complete: input={tuple(x.shape)} "
                f"-> output={tuple(out.shape)} | layers={self.num_layers} | "
                f"time={elapsed_ms:.2f}ms"
            )

        if return_attention_weights:
            return out, all_attention_weights

        return out

    def __repr__(self) -> str:
        return (
            f"TransformerEncoder("
            f"embedding_dim={self.embedding_dim}, "
            f"num_heads={self.num_heads}, "
            f"num_layers={self.num_layers}, "
            f"dropout={self.dropout_rate}"
            f")"
        )
