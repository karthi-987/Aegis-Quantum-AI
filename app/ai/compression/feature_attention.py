"""
Feature Attention Layer for Adaptive Feature Compression (Task 3.3).

Applies a learnable gating mechanism over input feature embedding dimensions to
dynamically weight the relative importance of cybersecurity threat features.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class FeatureAttention(nn.Module):
    """
    Learnable Feature Attention Layer.

    Computes dimension-wise attention weights bounded in [0, 1] using a two-layer
    gated MLP network, emphasizing high-information threat signals while dampening
    redundant or noisy features.

    Pipeline:
        Input Features (B, S, D)
            ↓
        Linear Projection (D → hidden_dim)
            ↓
        GELU Non-linearity
            ↓
        Linear Projection (hidden_dim → D)
            ↓
        Sigmoid Activation → Attention Weights ∈ [0, 1]
            ↓
        Element-wise Multiplication: Features ⊙ Attention Weights
            ↓
        Output Attention-Weighted Features (B, S, D)

    Parameters
    ----------
    embedding_dim : int
        Dimension of input feature embeddings (must be positive integer).
    hidden_dim : Optional[int], default=None
        Hidden dimension of the attention bottleneck. Defaults to max(embedding_dim // 2, 16).
    dropout : float, default=0.1
        Dropout probability applied after activation.

    Raises
    ------
    ValueError
        If embedding_dim <= 0, hidden_dim <= 0, or dropout outside [0.0, 1.0].
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be a positive integer, got {embedding_dim}."
            )

        if hidden_dim is None:
            hidden_dim = max(embedding_dim // 2, 16)

        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(
                f"hidden_dim must be a positive integer, got {hidden_dim}."
            )

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(
                f"dropout must be a float between 0.0 and 1.0, got {dropout}."
            )

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = float(dropout)

        # Gated attention MLP
        self.fc1 = nn.Linear(self.embedding_dim, self.hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.fc2 = nn.Linear(self.hidden_dim, self.embedding_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for Feature Attention.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, embedding_dim).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            - Weighted feature tensor of shape (batch_size, seq_len, embedding_dim).
            - Attention weights tensor of shape (batch_size, seq_len, embedding_dim).

        Raises
        ------
        TypeError
            If x is not a PyTorch Tensor.
        ValueError
            If x is not 3D or if trailing dimension does not match embedding_dim.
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

        if x.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected embedding_dim={self.embedding_dim}, "
                f"got {x.shape[-1]} (input shape: {tuple(x.shape)})."
            )

        # Compute feature importance scores
        attn = self.fc1(x)
        attn = self.activation(attn)
        attn = self.dropout(attn)
        attn = self.fc2(attn)
        attn_weights = self.sigmoid(attn)

        # Element-wise weighting
        weighted_features = x * attn_weights

        return weighted_features, attn_weights

    def __repr__(self) -> str:
        return (
            f"FeatureAttention("
            f"embedding_dim={self.embedding_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"dropout={self.dropout_rate}"
            f")"
        )
