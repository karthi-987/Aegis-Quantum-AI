"""
Fusion Gate Module for Aegis Quantum AI (Task 3.6).

Computes learnable channel-wise gating weights g ∈ [0, 1]^D to dynamically balance
classical and quantum representations.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class FusionGate(nn.Module):
    """
    Learnable Adaptive Fusion Gate Network.

    Computes channel-wise gating values g ∈ [0, 1] specifying the proportional
    contribution of classical information versus quantum information.

    Pipeline:
        Classical Features (B, ..., Dc) & Quantum Features (B, ..., Dq)
            ↓
        Linear Projections to fusion_dim -> (B, ..., Dfusion)
            ↓
        Concatenation -> (B, ..., 2 * Dfusion)
            ↓
        Linear Layer -> GELU -> Dropout -> Linear Layer
            ↓
        Sigmoid Activation -> Gate Values g ∈ [0, 1]^Dfusion

    Parameters
    ----------
    classical_dim : int
        Dimension of incoming classical feature vector.
    quantum_dim : int
        Dimension of incoming quantum feature vector.
    fusion_dim : int
        Target fused feature dimension.
    hidden_dim : Optional[int], default=None
        Hidden dimension of gate network. Defaults to fusion_dim.
    dropout : float, default=0.1
        Dropout probability.

    Raises
    ------
    ValueError
        If dimensions are non-positive or dropout is outside [0.0, 1.0].
    """

    def __init__(
        self,
        classical_dim: int,
        quantum_dim: int,
        fusion_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not isinstance(classical_dim, int) or classical_dim <= 0:
            raise ValueError(f"classical_dim must be a positive integer, got {classical_dim}.")

        if not isinstance(quantum_dim, int) or quantum_dim <= 0:
            raise ValueError(f"quantum_dim must be a positive integer, got {quantum_dim}.")

        if not isinstance(fusion_dim, int) or fusion_dim <= 0:
            raise ValueError(f"fusion_dim must be a positive integer, got {fusion_dim}.")

        if hidden_dim is None:
            hidden_dim = fusion_dim

        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be a positive integer, got {hidden_dim}.")

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(f"dropout must be a float between 0.0 and 1.0, got {dropout}.")

        self.classical_dim = classical_dim
        self.quantum_dim = quantum_dim
        self.fusion_dim = fusion_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = float(dropout)

        # Projections to common fusion dimension
        self.proj_classical = (
            nn.Linear(classical_dim, fusion_dim)
            if classical_dim != fusion_dim
            else nn.Identity()
        )
        self.proj_quantum = (
            nn.Linear(quantum_dim, fusion_dim)
            if quantum_dim != fusion_dim
            else nn.Identity()
        )

        # Gating MLP: operates on concatenated (2 * fusion_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(hidden_dim, fusion_dim),
            nn.Sigmoid(),
        )

    def forward(
        self, classical: torch.Tensor, quantum: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for Fusion Gate.

        Parameters
        ----------
        classical : torch.Tensor
            Classical features of shape (B, ..., classical_dim).
        quantum : torch.Tensor
            Quantum features of shape (B, ..., quantum_dim).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            - Projected classical features of shape (B, ..., fusion_dim).
            - Projected quantum features of shape (B, ..., fusion_dim).
            - Fusion gate tensor g of shape (B, ..., fusion_dim) with values in [0, 1].

        Raises
        ------
        TypeError
            If inputs are not PyTorch Tensors.
        ValueError
            If batch sizes or tensor dimensions mismatch.
        """
        if not isinstance(classical, torch.Tensor) or not isinstance(quantum, torch.Tensor):
            raise TypeError("Both classical and quantum inputs must be torch.Tensor instances.")

        if classical.shape[:-1] != quantum.shape[:-1]:
            raise ValueError(
                f"Batch/Sequence shape mismatch: classical shape {tuple(classical.shape)} "
                f"vs quantum shape {tuple(quantum.shape)}."
            )

        if classical.shape[-1] != self.classical_dim:
            raise ValueError(
                f"Classical feature dimension mismatch: expected classical_dim={self.classical_dim}, "
                f"got {classical.shape[-1]}."
            )

        if quantum.shape[-1] != self.quantum_dim:
            raise ValueError(
                f"Quantum feature dimension mismatch: expected quantum_dim={self.quantum_dim}, "
                f"got {quantum.shape[-1]}."
            )

        # Project both to fusion_dim
        c_proj = self.proj_classical(classical)
        q_proj = self.proj_quantum(quantum)

        # Concatenate along feature dimension
        combined = torch.cat([c_proj, q_proj], dim=-1)

        # Compute gating weights in [0, 1]
        gate = self.gate_mlp(combined)

        return c_proj, q_proj, gate

    def __repr__(self) -> str:
        return (
            f"FusionGate("
            f"classical_dim={self.classical_dim}, "
            f"quantum_dim={self.quantum_dim}, "
            f"fusion_dim={self.fusion_dim}"
            f")"
        )
