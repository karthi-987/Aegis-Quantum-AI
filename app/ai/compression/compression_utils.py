"""
Compression Utilities & Confidence Estimator for Aegis Quantum AI.

Provides the learnable CompressionConfidenceEstimator module and helper functions.
"""

from typing import Tuple
import torch
import torch.nn as nn


class CompressionConfidenceEstimator(nn.Module):
    """
    Learnable Compression Confidence Score Estimator.

    Estimates an information preservation ratio in [0.0, 1.0] representing how
    much essential threat intelligence signal is retained after dimensionality reduction.

    Pipeline:
        Uncompressed (B, S, Din) + Compressed (B, S, Dout)
            ↓
        Global Mean Pooling over sequence dimension → (B, Din) and (B, Dout)
            ↓
        Concatenation → (B, Din + Dout)
            ↓
        Linear Layer (Din + Dout → hidden_dim)
            ↓
        GELU
            ↓
        Linear Layer (hidden_dim → 1)
            ↓
        Sigmoid → Confidence Score ∈ [0.0, 1.0]

    Parameters
    ----------
    input_dim : int
        Dimension of uncompressed input features.
    compressed_dim : int
        Dimension of compressed latent features.
    hidden_dim : int, default=32
        Hidden dimension of the estimator network.

    Raises
    ------
    ValueError
        If input_dim <= 0, compressed_dim <= 0, or hidden_dim <= 0.
    """

    def __init__(
        self,
        input_dim: int,
        compressed_dim: int,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()

        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(
                f"input_dim must be a positive integer, got {input_dim}."
            )

        if not isinstance(compressed_dim, int) or compressed_dim <= 0:
            raise ValueError(
                f"compressed_dim must be a positive integer, got {compressed_dim}."
            )

        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(
                f"hidden_dim must be a positive integer, got {hidden_dim}."
            )

        self.input_dim = input_dim
        self.compressed_dim = compressed_dim
        self.hidden_dim = hidden_dim

        # Estimator MLP
        self.fc1 = nn.Linear(input_dim + compressed_dim, hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        uncompressed: torch.Tensor,
        compressed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass for confidence score estimation.

        Parameters
        ----------
        uncompressed : torch.Tensor
            Original tensor of shape (batch_size, seq_len, input_dim).
        compressed : torch.Tensor
            Compressed tensor of shape (batch_size, seq_len, compressed_dim).

        Returns
        -------
        torch.Tensor
            Confidence score tensor of shape (batch_size, 1) with values in [0.0, 1.0].
        """
        if not isinstance(uncompressed, torch.Tensor) or not isinstance(compressed, torch.Tensor):
            raise TypeError("Both uncompressed and compressed inputs must be torch.Tensor instances.")

        if uncompressed.dim() != 3 or compressed.dim() != 3:
            raise ValueError(
                f"Expected 3D tensors, got uncompressed shape {tuple(uncompressed.shape)} "
                f"and compressed shape {tuple(compressed.shape)}."
            )

        # Global average pooling over sequence dimension: (B, S, D) -> (B, D)
        pool_orig = uncompressed.mean(dim=1)
        pool_comp = compressed.mean(dim=1)

        # Concatenate pooled representations: (B, input_dim + compressed_dim)
        combined = torch.cat([pool_orig, pool_comp], dim=-1)

        # Estimate confidence score
        out = self.fc1(combined)
        out = self.activation(out)
        out = self.fc2(out)
        confidence = self.sigmoid(out)

        return confidence

    def __repr__(self) -> str:
        return (
            f"CompressionConfidenceEstimator("
            f"input_dim={self.input_dim}, "
            f"compressed_dim={self.compressed_dim}, "
            f"hidden_dim={self.hidden_dim}"
            f")"
        )


def validate_compression_dimensions(input_dim: int, compressed_dim: int) -> None:
    """
    Validates input and output dimensions for compression modules.

    Raises
    ------
    ValueError
        If dimensions are non-positive or if compressed_dim >= input_dim.
    """
    if not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(
            f"input_dim must be a positive integer, got {input_dim} (type: {type(input_dim).__name__})."
        )

    if not isinstance(compressed_dim, int) or compressed_dim <= 0:
        raise ValueError(
            f"compressed_dim must be a positive integer, got {compressed_dim} (type: {type(compressed_dim).__name__})."
        )

    if compressed_dim >= input_dim:
        raise ValueError(
            f"compressed_dim ({compressed_dim}) must be strictly less than input_dim ({input_dim}). "
            f"Compression requires dimension reduction."
        )
