"""
FeatureEmbedding — PyTorch Feature Embedding Layer for Tabular & Cybersecurity Data.

Converts dense continuous/tabular input feature vectors into high-dimensional
representation space suitable for Transformer and hybrid quantum processing architectures.

Pipeline Sequence:
    Input Features (batch_size, input_dim)
        ↓
    Linear Projection (input_dim → embedding_dim)
        ↓
    Layer Normalization (LayerNorm over embedding_dim)
        ↓
    GELU Activation
        ↓
    Dropout
        ↓
    Output Embedding (batch_size, embedding_dim)
"""

from typing import Union
import torch
import torch.nn as nn


class FeatureEmbedding(nn.Module):
    """
    Dense Feature Embedding Layer.

    Projects tabular continuous/encoded feature vectors into a d-dimensional
    embedding space for downstream Transformer processing.

    Parameters
    ----------
    input_dim : int
        Dimension of input feature vector (must be positive integer).
    embedding_dim : int, default=128
        Dimension of output embedding space (must be positive integer).
    dropout : float, default=0.1
        Dropout rate applied after activation (must be between 0.0 and 1.0).

    Raises
    ------
    ValueError
        If input_dim or embedding_dim is <= 0, or if dropout rate is outside [0.0, 1.0].
    TypeError
        If non-tensor inputs or non-integer dimensions are provided.
    """

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # Validate initialization arguments
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(
                f"input_dim must be a positive integer, got {input_dim} (type: {type(input_dim).__name__})."
            )

        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be a positive integer, got {embedding_dim} (type: {type(embedding_dim).__name__})."
            )

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(
                f"dropout rate must be a float between 0.0 and 1.0, got {dropout}."
            )

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.dropout_rate = float(dropout)

        # Pipeline modules
        self.linear = nn.Linear(in_features=self.input_dim, out_features=self.embedding_dim)
        self.layer_norm = nn.LayerNorm(normalized_shape=self.embedding_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(p=self.dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for feature embedding.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim) or (..., input_dim).

        Returns
        -------
        torch.Tensor
            Output embedding tensor of shape (batch_size, embedding_dim) or (..., embedding_dim).

        Raises
        ------
        TypeError
            If x is not a PyTorch Tensor.
        ValueError
            If x has incorrect shape or trailing dimension does not match input_dim.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"Expected input to be a torch.Tensor, but got {type(x).__name__}."
            )

        if x.dim() < 2:
            raise ValueError(
                f"Expected input tensor to have at least 2 dimensions (batch_size, input_dim), "
                f"but got shape {tuple(x.shape)} ({x.dim()}D)."
            )

        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Input tensor trailing dimension mismatch: expected input_dim={self.input_dim}, "
                f"but got tensor of shape {tuple(x.shape)} (last dimension is {x.shape[-1]})."
            )

        # Pipeline execution: Linear -> LayerNorm -> GELU -> Dropout
        out = self.linear(x)
        out = self.layer_norm(out)
        out = self.activation(out)
        out = self.dropout(out)

        return out

    def __repr__(self) -> str:
        return (
            f"FeatureEmbedding("
            f"input_dim={self.input_dim}, "
            f"embedding_dim={self.embedding_dim}, "
            f"dropout={self.dropout_rate}"
            f")"
        )
