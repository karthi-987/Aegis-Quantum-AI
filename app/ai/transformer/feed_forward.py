"""
Position-wise Feed-Forward Network (FFN) Module for Aegis Quantum AI.

Applies two linear transformations with a GELU non-linearity and dropout in between.
"""

from typing import Optional
import torch
import torch.nn as nn


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Architecture:
        Linear(embedding_dim -> ffn_hidden_dim)
            ↓
        GELU Activation
            ↓
        Dropout
            ↓
        Linear(ffn_hidden_dim -> embedding_dim)
            ↓
        Dropout

    Parameters
    ----------
    embedding_dim : int
        Dimension of input and output feature vectors.
    ffn_hidden_dim : Optional[int], default=None
        Hidden dimension of the feed-forward network.
        Defaults to 4 * embedding_dim if not specified.
    dropout : float, default=0.1
        Dropout probability.

    Raises
    ------
    ValueError
        If embedding_dim <= 0, ffn_hidden_dim <= 0, or dropout outside [0.0, 1.0].
    """

    def __init__(
        self,
        embedding_dim: int,
        ffn_hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be a positive integer, got {embedding_dim}."
            )

        if ffn_hidden_dim is None:
            ffn_hidden_dim = 4 * embedding_dim

        if not isinstance(ffn_hidden_dim, int) or ffn_hidden_dim <= 0:
            raise ValueError(
                f"ffn_hidden_dim must be a positive integer, got {ffn_hidden_dim}."
            )

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(
                f"dropout must be a float between 0.0 and 1.0, got {dropout}."
            )

        self.embedding_dim = embedding_dim
        self.ffn_hidden_dim = ffn_hidden_dim
        self.dropout_rate = float(dropout)

        self.fc1 = nn.Linear(self.embedding_dim, self.ffn_hidden_dim)
        self.activation = nn.GELU()
        self.dropout1 = nn.Dropout(p=self.dropout_rate)
        self.fc2 = nn.Linear(self.ffn_hidden_dim, self.embedding_dim)
        self.dropout2 = nn.Dropout(p=self.dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for Position-wise Feed-Forward Network.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (..., embedding_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (..., embedding_dim).
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"Expected input x to be a torch.Tensor, got {type(x).__name__}."
            )

        if x.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected embedding_dim={self.embedding_dim}, "
                f"got {x.shape[-1]} (input shape: {tuple(x.shape)})."
            )

        out = self.fc1(x)
        out = self.activation(out)
        out = self.dropout1(out)
        out = self.fc2(out)
        out = self.dropout2(out)

        return out

    def __repr__(self) -> str:
        return (
            f"PositionwiseFeedForward("
            f"embedding_dim={self.embedding_dim}, "
            f"ffn_hidden_dim={self.ffn_hidden_dim}, "
            f"dropout={self.dropout_rate}"
            f")"
        )
