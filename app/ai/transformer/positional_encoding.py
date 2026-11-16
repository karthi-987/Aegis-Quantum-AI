"""
Sinusoidal Positional Encoding Module for Aegis Quantum AI.

Adds position-dependent signals to input feature embeddings using fixed
sinusoidal functions of different frequencies.
"""

import math
from typing import Optional
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding Module.

    Calculates sinusoidal positional encodings and adds them to the input
    embeddings to provide the model with sequence ordering information.

    PE_(pos, 2i)   = sin(pos / 10000^(2i / embedding_dim))
    PE_(pos, 2i+1) = cos(pos / 10000^(2i / embedding_dim))

    Parameters
    ----------
    embedding_dim : int
        Dimension of feature embeddings (must be positive integer).
    max_seq_len : int, default=5000
        Maximum sequence length supported by the precomputed buffer.
    dropout : float, default=0.1
        Dropout probability applied after adding positional encodings.

    Raises
    ------
    ValueError
        If embedding_dim <= 0, max_seq_len <= 0, or dropout outside [0.0, 1.0].
    """

    def __init__(
        self,
        embedding_dim: int,
        max_seq_len: int = 5000,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be a positive integer, got {embedding_dim}."
            )

        if not isinstance(max_seq_len, int) or max_seq_len <= 0:
            raise ValueError(
                f"max_seq_len must be a positive integer, got {max_seq_len}."
            )

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(
                f"dropout must be a float between 0.0 and 1.0, got {dropout}."
            )

        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        self.dropout_rate = float(dropout)

        self.dropout = nn.Dropout(p=self.dropout_rate)

        # Precompute positional encodings matrix of shape (1, max_seq_len, embedding_dim)
        pe = torch.zeros(max_seq_len, embedding_dim, dtype=torch.float32)
        position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / embedding_dim)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: embedding_dim // 2])

        # Reshape to (1, max_seq_len, embedding_dim) for batch-first broadcasting
        pe = pe.unsqueeze(0)

        # Register as buffer so it moves automatically with model parameters to CPU/GPU
        self.register_buffer("pe", pe, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for Positional Encoding.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, embedding_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, seq_len, embedding_dim).

        Raises
        ------
        TypeError
            If x is not a PyTorch Tensor.
        ValueError
            If x is not 3D or if x.shape[-1] != embedding_dim or seq_len > max_seq_len.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"Expected x to be a torch.Tensor, got {type(x).__name__}."
            )

        if x.dim() != 3:
            raise ValueError(
                f"Expected 3D input tensor of shape (batch_size, seq_len, embedding_dim), "
                f"but got shape {tuple(x.shape)} ({x.dim()}D)."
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

        # Add sliced positional encoding to input (broadcasting over batch dimension)
        # pe buffer has shape (1, max_seq_len, embedding_dim)
        pe_slice = self.pe[:, :seq_len, :]  # (1, seq_len, embedding_dim)
        out = x + pe_slice

        return self.dropout(out)

    def __repr__(self) -> str:
        return (
            f"PositionalEncoding("
            f"embedding_dim={self.embedding_dim}, "
            f"max_seq_len={self.max_seq_len}, "
            f"dropout={self.dropout_rate}"
            f")"
        )
