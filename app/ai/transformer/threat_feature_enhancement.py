"""
Threat Feature Enhancement (TFE) Module for Aegis Quantum AI.

Research Innovation:
    In standard NLP Transformers, self-attention and positionwise feed-forward
    networks operate under linguistic syntax assumptions. Tabular cybersecurity
    threat intelligence data (e.g., packet header metrics, netflow frequencies,
    cryptographic anomaly flags, system call hashes) exhibits non-contiguous,
    high-cardinality, multi-modal feature distributions with non-linear cross-correlations.

    The Threat Feature Enhancement (TFE) module is positioned after standard
    Transformer attention and FFN blocks. It applies specialized non-linear
    residual feature refinement designed to capture fine-grained threat signals,
    stabilize variance across diverse cybersecurity metrics, and prepare the
    contextual representation for downstream Adaptive Feature Compression (AFC)
    and hybrid quantum layers.

Pipeline:
    Transformer Output (B, S, D)
        ↓
    LayerNorm
        ↓
    Linear (embedding_dim -> tfe_hidden_dim)
        ↓
    GELU
        ↓
    Dropout
        ↓
    Linear (tfe_hidden_dim -> embedding_dim)
        ↓
    Residual Connection (+ input)
        ↓
    LayerNorm
        ↓
    Enhanced Output (B, S, D)
"""

from typing import Optional
import torch
import torch.nn as nn


class ThreatFeatureEnhancement(nn.Module):
    """
    Threat Feature Enhancement (TFE) Module.

    Refines contextual embeddings extracted by the self-attention mechanism by
    applying localized non-linear threat feature projection and double layer-normalization
    with residual skip connections.

    Parameters
    ----------
    embedding_dim : int
        Dimension of feature embeddings.
    tfe_hidden_dim : Optional[int], default=None
        Hidden expansion dimension for threat enhancement MLP.
        Defaults to 2 * embedding_dim if not specified.
    dropout : float, default=0.1
        Dropout rate for regularizing threat feature projections.

    Raises
    ------
    ValueError
        If embedding_dim <= 0, tfe_hidden_dim <= 0, or dropout outside [0.0, 1.0].
    """

    def __init__(
        self,
        embedding_dim: int,
        tfe_hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be a positive integer, got {embedding_dim}."
            )

        if tfe_hidden_dim is None:
            tfe_hidden_dim = 2 * embedding_dim

        if not isinstance(tfe_hidden_dim, int) or tfe_hidden_dim <= 0:
            raise ValueError(
                f"tfe_hidden_dim must be a positive integer, got {tfe_hidden_dim}."
            )

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(
                f"dropout must be a float between 0.0 and 1.0, got {dropout}."
            )

        self.embedding_dim = embedding_dim
        self.tfe_hidden_dim = tfe_hidden_dim
        self.dropout_rate = float(dropout)

        # Pre-normalization
        self.norm1 = nn.LayerNorm(normalized_shape=self.embedding_dim)

        # Feature refinement MLP
        self.fc1 = nn.Linear(self.embedding_dim, self.tfe_hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.fc2 = nn.Linear(self.tfe_hidden_dim, self.embedding_dim)

        # Post-normalization
        self.norm2 = nn.LayerNorm(normalized_shape=self.embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for Threat Feature Enhancement.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, embedding_dim) or (..., embedding_dim).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, seq_len, embedding_dim) preserving original shape.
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

        residual = x

        # Step 1: Pre-LayerNorm
        out = self.norm1(x)

        # Step 2: Non-linear Threat Feature Refinement MLP
        out = self.fc1(out)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.fc2(out)

        # Step 3: Residual Connection
        out = residual + out

        # Step 4: Post-LayerNorm
        out = self.norm2(out)

        return out

    def __repr__(self) -> str:
        return (
            f"ThreatFeatureEnhancement("
            f"embedding_dim={self.embedding_dim}, "
            f"tfe_hidden_dim={self.tfe_hidden_dim}, "
            f"dropout={self.dropout_rate}"
            f")"
        )
