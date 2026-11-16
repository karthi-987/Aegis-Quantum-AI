"""
Threat Attention Gate & Multi-Head Threat Attention Modules for Aegis Quantum AI (Task 3.7).

Implements Softmax feature-dimension gating and multi-head attention over threat channels.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class ThreatAttentionGate(nn.Module):
    """
    Threat Attention Gate.

    Applies a Softmax probability distribution over the feature dimension D to dynamically
    amplify threat-relevant channels and suppress background hybrid noise.

    Pipeline:
        Input Features (B, ..., D)
            ↓
        Linear(D → hidden_dim)
            ↓
        GELU
            ↓
        Linear(hidden_dim → D)
            ↓
        Softmax(dim=-1) → Attention Weights ∈ [0, 1]^D where ∑ a_d = 1.0
            ↓
        Element-wise Multiplication: Features ⊙ Attention Weights
            ↓
        Threat-Aware Output Representation (B, ..., D)

    Parameters
    ----------
    input_dim : int
        Feature dimension D.
    hidden_dim : Optional[int], default=None
        Hidden dimension of gate MLP. Defaults to max(input_dim // 2, 16).
    dropout : float, default=0.1
        Dropout probability.

    Raises
    ------
    ValueError
        If input_dim <= 0, hidden_dim <= 0, or dropout outside [0.0, 1.0].
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}.")

        if hidden_dim is None:
            hidden_dim = max(input_dim // 2, 16)

        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be a positive integer, got {hidden_dim}.")

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(f"dropout must be a float between 0.0 and 1.0, got {dropout}.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = float(dropout)

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, input_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for Threat Attention Gate.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (B, ..., input_dim).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            - Threat-aware feature tensor of shape (B, ..., input_dim).
            - Attention weights tensor of shape (B, ..., input_dim) where sum(dim=-1) == 1.0.

        Raises
        ------
        TypeError
            If x is not a PyTorch Tensor.
        ValueError
            If last dimension of x does not match input_dim.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected input x to be torch.Tensor, got {type(x).__name__}.")

        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected input_dim={self.input_dim}, got {x.shape[-1]}."
            )

        attn = self.fc1(x)
        attn = self.activation(attn)
        attn = self.dropout(attn)
        attn = self.fc2(attn)

        # Softmax probability distribution over feature dimension
        attn_weights = self.softmax(attn)

        # Element-wise amplification
        weighted = x * attn_weights

        return weighted, attn_weights


class MultiHeadThreatAttention(nn.Module):
    """
    Multi-Head Threat Attention.

    Splits the feature dimension D into num_heads sub-spaces (head_dim = D / num_heads),
    allowing each head to independently focus on different cybersecurity threat characteristics.

    Parameters
    ----------
    input_dim : int, default=64
        Total input feature dimension D (must be divisible by num_heads).
    num_heads : int, default=4
        Number of attention heads.
    dropout : float, default=0.1
        Dropout probability.

    Raises
    ------
    ValueError
        If input_dim is not divisible by num_heads or parameters are invalid.
    """

    def __init__(
        self,
        input_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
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

        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        self.dropout_rate = float(dropout)

        # Head attention gates
        self.head_gates = nn.ModuleList(
            [ThreatAttentionGate(input_dim=self.head_dim, dropout=dropout) for _ in range(num_heads)]
        )

        self.out_proj = nn.Linear(input_dim, input_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for Multi-Head Threat Attention.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (B, ..., input_dim).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            - Multi-head threat attention output tensor of shape (B, ..., input_dim).
            - Consolidated attention weights tensor of shape (B, ..., input_dim).
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected input x to be torch.Tensor, got {type(x).__name__}.")

        shape_prefix = x.shape[:-1]
        feat_dim = x.shape[-1]

        if feat_dim != self.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected input_dim={self.input_dim}, got {feat_dim}."
            )

        # Reshape to separate heads: (B, ..., num_heads, head_dim)
        x_reshaped = x.view(*shape_prefix, self.num_heads, self.head_dim)

        head_outputs = []
        head_weights = []

        for h in range(self.num_heads):
            x_h = x_reshaped[..., h, :]  # (B, ..., head_dim)
            out_h, weights_h = self.head_gates[h](x_h)
            head_outputs.append(out_h)
            head_weights.append(weights_h)

        # Concatenate head outputs along last dimension -> (B, ..., input_dim)
        concat_out = torch.cat(head_outputs, dim=-1)
        concat_weights = torch.cat(head_weights, dim=-1)

        output = self.out_proj(concat_out)

        return output, concat_weights
