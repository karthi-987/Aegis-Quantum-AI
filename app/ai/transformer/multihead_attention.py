"""
Multi-Head Self-Attention Module for Aegis Quantum AI.

Computes scaled dot-product attention across multiple head spaces for tabular
and sequence-based cybersecurity feature representations.
"""

import math
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention (MHSA) Module.

    Pipeline:
        Input (B, S, D)
            ↓
        Q, K, V Linear Projections
            ↓
        Reshape & Transpose → (B, num_heads, S, head_dim)
            ↓
        Scaled Dot-Product Attention: Softmax( (Q @ K^T) / sqrt(head_dim) + mask )
            ↓
        Dropout on Attention Weights
            ↓
        Context Vector Output → (B, num_heads, S, head_dim)
            ↓
        Concatenate Heads & Output Projection → (B, S, D)

    Parameters
    ----------
    embedding_dim : int
        Total dimension of input & output embeddings (must be divisible by num_heads).
    num_heads : int
        Number of attention heads (must be positive integer).
    dropout : float, default=0.1
        Dropout probability applied to attention weights.

    Raises
    ------
    ValueError
        If embedding_dim is not divisible by num_heads, or if parameters are invalid.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be a positive integer, got {embedding_dim}."
            )

        if not isinstance(num_heads, int) or num_heads <= 0:
            raise ValueError(
                f"num_heads must be a positive integer, got {num_heads}."
            )

        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads}). "
                f"Remainder is {embedding_dim % num_heads}."
            )

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(
                f"dropout must be a float between 0.0 and 1.0, got {dropout}."
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.dropout_rate = float(dropout)

        # Projections for Query, Key, Value
        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)

        # Output projection
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

        self.attn_dropout = nn.Dropout(p=self.dropout_rate)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass for Multi-Head Self-Attention.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, embedding_dim).
        mask : Optional[torch.Tensor], default=None
            Optional attention mask tensor. Broadcastable to (batch_size, num_heads, seq_len, seq_len).
            Values should be 0 (keep) or float('-inf') (mask out) or boolean mask where True = keep.
        return_attention_weights : bool, default=False
            If True, returns tuple (output_tensor, attention_weights).
            Else returns output_tensor.

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            Output tensor of shape (batch_size, seq_len, embedding_dim),
            and optionally attention weights of shape (batch_size, num_heads, seq_len, seq_len).
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"Expected input x to be a torch.Tensor, got {type(x).__name__}."
            )

        if x.dim() != 3:
            raise ValueError(
                f"Expected 3D input tensor of shape (batch_size, seq_len, embedding_dim), "
                f"got shape {tuple(x.shape)} ({x.dim()}D)."
            )

        batch_size, seq_len, feat_dim = x.shape

        if feat_dim != self.embedding_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected embedding_dim={self.embedding_dim}, "
                f"got {feat_dim} (input shape: {tuple(x.shape)})."
            )

        # Projections: (B, S, D) -> (B, S, D)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape to multi-head shape: (B, S, num_heads, head_dim) -> (B, num_heads, S, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (B, num_heads, S, S)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Apply attention mask if provided
        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask

        # Softmax over key sequence dimension
        attn_weights = torch.softmax(scores, dim=-1)

        # Apply dropout to attention weights
        attn_weights_dropped = self.attn_dropout(attn_weights)

        # Context vector: (B, num_heads, S, head_dim)
        context = torch.matmul(attn_weights_dropped, v)

        # Transpose back and concatenate heads: (B, S, num_heads, head_dim) -> (B, S, D)
        context = (
            context.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.embedding_dim)
        )

        # Final linear output projection
        output = self.out_proj(context)

        if return_attention_weights:
            return output, attn_weights

        return output

    def __repr__(self) -> str:
        return (
            f"MultiHeadSelfAttention("
            f"embedding_dim={self.embedding_dim}, "
            f"num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}, "
            f"dropout={self.dropout_rate}"
            f")"
        )
