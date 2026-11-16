"""
Fusion Utilities, Residual Pathway, and Fusion Confidence Calculator for Aegis Quantum AI (Task 3.6).

Provides adaptive element-wise fusion, residual skip connection processing, and confidence metadata calculation.
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn as nn


class AdaptiveFusionLayer(nn.Module):
    """
    Adaptive Fusion Layer.

    Computes convex element-wise combination of classical and quantum representations:
    Fused = Gate * Classical + (1 - Gate) * Quantum
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        c_proj: torch.Tensor,
        q_proj: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """
        Executes adaptive gating fusion.

        Parameters
        ----------
        c_proj : torch.Tensor
            Projected classical features of shape (..., fusion_dim).
        q_proj : torch.Tensor
            Projected quantum features of shape (..., fusion_dim).
        gate : torch.Tensor
            Gate tensor of shape (..., fusion_dim) with values in [0, 1].

        Returns
        -------
        torch.Tensor
            Fused feature representation of shape (..., fusion_dim).
        """
        fused = gate * c_proj + (1.0 - gate) * q_proj
        return fused


class ResidualPathway(nn.Module):
    """
    Residual Pathway with Feed-Forward Refinement.

    Pipeline:
        Classical Shortcut (input_dim → fusion_dim)
            ↓
        Residual Addition (Fused + Classical Shortcut)
            ↓
        LayerNorm
            ↓
        Dropout
            ↓
        Feed-Forward MLP (Linear → GELU → Dropout → Linear → Dropout)
            ↓
        Output Fused Features
    """

    def __init__(
        self,
        classical_dim: int,
        fusion_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.classical_dim = classical_dim
        self.fusion_dim = fusion_dim
        self.dropout_rate = float(dropout)

        # Classical residual projection shortcut
        self.shortcut = (
            nn.Linear(classical_dim, fusion_dim)
            if classical_dim != fusion_dim
            else nn.Identity()
        )

        self.norm1 = nn.LayerNorm(fusion_dim)
        self.dropout1 = nn.Dropout(p=self.dropout_rate)

        # Feedforward refinement block
        hidden_dim = 2 * fusion_dim
        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(hidden_dim, fusion_dim),
            nn.Dropout(p=self.dropout_rate),
        )
        self.norm2 = nn.LayerNorm(fusion_dim)

    def forward(self, fused: torch.Tensor, classical_orig: torch.Tensor) -> torch.Tensor:
        """
        Applies residual connection and feedforward refinement.

        Parameters
        ----------
        fused : torch.Tensor
            Fused features of shape (..., fusion_dim).
        classical_orig : torch.Tensor
            Original classical features of shape (..., classical_dim).

        Returns
        -------
        torch.Tensor
            Refined fused features of shape (..., fusion_dim).
        """
        shortcut_val = self.shortcut(classical_orig)
        out = self.norm1(fused + shortcut_val)
        out = self.dropout1(out)

        # Feedforward refinement
        ffn_out = self.ffn(out)
        out = self.norm2(out + ffn_out)

        return out


class FusionConfidenceCalculator:
    """
    Fusion Confidence Calculator.

    Calculates analytical metrics describing the relative classical vs quantum
    contributions and the stability of the hybrid fusion process for dashboard rendering.
    """

    @staticmethod
    def calculate_confidence(gate: torch.Tensor) -> Dict[str, Any]:
        """
        Computes fusion contribution percentages and stability score.

        Parameters
        ----------
        gate : torch.Tensor
            Gate tensor of shape (..., fusion_dim) with values in [0, 1].

        Returns
        -------
        Dict[str, Any]
            Metadata dictionary containing:
            - classical_contribution: float (0.0 to 1.0)
            - quantum_contribution: float (0.0 to 1.0)
            - fusion_stability_score: float (0.0 to 1.0)
        """
        with torch.no_grad():
            gate_detached = gate.detach()
            c_contrib = float(gate_detached.mean().item())
            q_contrib = float((1.0 - gate_detached).mean().item())

            # Stability score: 1.0 minus normalized variance of gate decisions
            std_val = float(gate_detached.std().item()) if gate_detached.numel() > 1 else 0.0
            stability = max(0.0, min(1.0, 1.0 - 2.0 * std_val))

            return {
                "classical_contribution": round(c_contrib, 4),
                "quantum_contribution": round(q_contrib, 4),
                "fusion_stability_score": round(stability, 4),
            }
