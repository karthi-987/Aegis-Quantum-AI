"""
Residual Hybrid Fusion (RHF) Module for Aegis Quantum AI (Task 3.6).

RESEARCH CONTRIBUTION & ARCHITECTURAL MOTIVATION:
--------------------------------------------------
1. Why Adaptive Gating is Superior to Simple Concatenation:
   Traditional hybrid models simply concatenate classical embeddings x_c and quantum
   expectation vectors x_q ([x_c || x_q]), assigning equal static weighting to both.
   However, NISQ quantum circuits can experience measurement noise or barren plateaus,
   causing quantum features to be unreliable during early training epochs.
   The Adaptive Fusion Gate dynamically computes channel-wise weights g = σ(W2 GELU(W1 [x_c || x_q])) ∈ [0, 1]^D,
   allowing the network to dynamically rely on robust classical features early in training
   and gradually integrate non-linear quantum Hilbert space features as VQC parameters converge.

2. Why Residual Fusion Improves Optimization:
   Adding a residual projection shortcut W_res x_c directly from the classical branch provides
   an uninhibited gradient pathway back to the Transformer Encoder and Feature Embedding layers.
   This prevents gradient bottlenecks or vanishing gradients when backpropagating through NISQ
   quantum expectation measurements.

3. How the Fusion Gate Balances Classical and Quantum Representations:
   For each feature channel i, g_i → 1 emphasizes classical information, while g_i → 0 emphasizes
   quantum information. The fused representation F = g ⊙ x_c' + (1 - g) ⊙ x_q' dynamically selects
   the optimal feature blend per dimension.

4. Improvement to Hybrid Quantum-Classical Learning:
   RHF unifies high-dimensional classical representation power with non-linear quantum state space
   correlations into a single, stably differentiable latent representation tailored for downstream
   threat classification.

Pipeline:
    Classical Features (B, ..., Dc) & Quantum Features (B, ..., Dq)
        ↓
    Fusion Gate Network (Learnable Weights g ∈ [0, 1]^Dfusion)
        ↓
    Adaptive Fusion: F = g ⊙ x_c' + (1 - g) ⊙ x_q'
        ↓
    Residual Projection Shortcut (W_res x_c) + Fused Tensor
        ↓
    LayerNorm & Feed-Forward Refinement
        ↓
    Fusion Confidence Metadata Calculation
        ↓
    Fused Latent Features (B, ..., Dfusion) + Optional (Gate Tensor, Confidence Dict)
"""

from typing import Dict, Any, Optional, Tuple, Union
import torch
import torch.nn as nn

from app.ai.fusion.fusion_gate import FusionGate
from app.ai.fusion.fusion_utils import (
    AdaptiveFusionLayer,
    ResidualPathway,
    FusionConfidenceCalculator,
)
from app.core.logging import logger


class ResidualHybridFusion(nn.Module):
    """
    Residual Hybrid Fusion (RHF) Module.

    Adaptively fuses classical Transformer representations with quantum VQC feature vectors
    using trainable gating, residual shortcuts, and confidence metadata calculation.

    Parameters
    ----------
    classical_dim : int
        Dimension of classical input features.
    quantum_dim : int
        Dimension of quantum input features.
    fusion_dim : int, default=64
        Target output fused feature dimension.
    hidden_dim : Optional[int], default=None
        Hidden dimension of fusion gate and refinement FFN.
    dropout : float, default=0.1
        Dropout probability.
    use_residual : bool, default=True
        If True, includes classical residual shortcut pathway.
    return_gate : bool, default=False
        Default setting for returning gate tensor in forward().
    return_confidence : bool, default=False
        Default setting for returning confidence metadata dict in forward().

    Raises
    ------
    ValueError
        If dimensions are non-positive or dropout is outside [0.0, 1.0].
    """

    def __init__(
        self,
        classical_dim: int,
        quantum_dim: int,
        fusion_dim: int = 64,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        use_residual: bool = True,
        return_gate: bool = False,
        return_confidence: bool = False,
    ) -> None:
        super().__init__()

        if not isinstance(classical_dim, int) or classical_dim <= 0:
            raise ValueError(f"classical_dim must be a positive integer, got {classical_dim}.")

        if not isinstance(quantum_dim, int) or quantum_dim <= 0:
            raise ValueError(f"quantum_dim must be a positive integer, got {quantum_dim}.")

        if not isinstance(fusion_dim, int) or fusion_dim <= 0:
            raise ValueError(f"fusion_dim must be a positive integer, got {fusion_dim}.")

        if not isinstance(dropout, (int, float)) or not (0.0 <= dropout <= 1.0):
            raise ValueError(f"dropout must be a float between 0.0 and 1.0, got {dropout}.")

        self.classical_dim = classical_dim
        self.quantum_dim = quantum_dim
        self.fusion_dim = fusion_dim
        self.hidden_dim = hidden_dim or fusion_dim
        self.dropout_rate = float(dropout)
        self.use_residual = use_residual
        self.default_return_gate = return_gate
        self.default_return_confidence = return_confidence

        # Sub-modules
        self.gate_network = FusionGate(
            classical_dim=classical_dim,
            quantum_dim=quantum_dim,
            fusion_dim=fusion_dim,
            hidden_dim=self.hidden_dim,
            dropout=dropout,
        )
        self.adaptive_fusion = AdaptiveFusionLayer()

        if use_residual:
            self.residual_pathway = ResidualPathway(
                classical_dim=classical_dim,
                fusion_dim=fusion_dim,
                dropout=dropout,
            )
        else:
            self.norm_out = nn.LayerNorm(fusion_dim)

    def forward(
        self,
        classical: torch.Tensor,
        quantum: torch.Tensor,
        return_gate: Optional[bool] = None,
        return_confidence: Optional[bool] = None,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, Dict[str, Any]],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]],
    ]:
        """
        Forward pass for Residual Hybrid Fusion.

        Parameters
        ----------
        classical : torch.Tensor
            Classical features of shape (B, ..., classical_dim).
        quantum : torch.Tensor
            Quantum features of shape (B, ..., quantum_dim).
        return_gate : Optional[bool], default=None
            Overrides instance setting if specified.
        return_confidence : Optional[bool], default=None
            Overrides instance setting if specified.

        Returns
        -------
        Union[torch.Tensor, Tuple[...]]
            - Fused feature tensor of shape (B, ..., fusion_dim).
            - (Optional) Gate tensor of shape (B, ..., fusion_dim).
            - (Optional) Confidence metadata dictionary.
        """
        ret_gate = return_gate if return_gate is not None else self.default_return_gate
        ret_conf = return_confidence if return_confidence is not None else self.default_return_confidence

        if not isinstance(classical, torch.Tensor) or not isinstance(quantum, torch.Tensor):
            raise TypeError("Both classical and quantum inputs must be torch.Tensor instances.")

        if classical.shape[:-1] != quantum.shape[:-1]:
            raise ValueError(
                f"Batch/Sequence shape mismatch: classical shape {tuple(classical.shape)} "
                f"vs quantum shape {tuple(quantum.shape)}."
            )

        # Step 1: Fusion Gate Computation
        c_proj, q_proj, gate = self.gate_network(classical, quantum)

        # Step 2: Adaptive Convex Combination
        fused = self.adaptive_fusion(c_proj, q_proj, gate)

        # Step 3: Residual Pathway & Refinement
        if self.use_residual:
            output = self.residual_pathway(fused, classical)
        else:
            output = self.norm_out(fused)

        # Step 4: Confidence Score Calculation
        confidence_meta = FusionConfidenceCalculator.calculate_confidence(gate)

        if ret_gate and ret_conf:
            return output, gate, confidence_meta
        elif ret_gate:
            return output, gate
        elif ret_conf:
            return output, confidence_meta

        return output

    def __repr__(self) -> str:
        return (
            f"ResidualHybridFusion("
            f"classical_dim={self.classical_dim}, "
            f"quantum_dim={self.quantum_dim}, "
            f"fusion_dim={self.fusion_dim}, "
            f"use_residual={self.use_residual}"
            f")"
        )
