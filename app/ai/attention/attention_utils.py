"""
Context Refinement Block and Threat Importance Metrics Calculator for Aegis Quantum AI (Task 3.7).

Provides context refinement processing (residual addition + LayerNorm + FFN) and interpretability metrics.
"""

import math
from typing import Dict, Any, List
import torch
import torch.nn as nn

from app.ai.attention.attention_gate import MultiHeadThreatAttention


class ContextRefinementBlock(nn.Module):
    """
    Context Refinement Block.

    Pipeline:
        Input Features (B, ..., D)
            ↓
        Multi-Head Threat Attention
            ↓
        Residual Addition (+ Input) [Optional]
            ↓
        LayerNorm 1
            ↓
        Feed Forward Network (Linear → GELU → Dropout → Linear → Dropout)
            ↓
        Residual Addition (+ Pre-FFN Input)
            ↓
        LayerNorm 2
            ↓
        Refined Feature Representation (B, ..., D)
    """

    def __init__(
        self,
        input_dim: int = 64,
        num_heads: int = 4,
        ffn_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_residual: bool = True,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.num_heads = num_heads
        self.use_residual = use_residual
        self.dropout_rate = float(dropout)

        self.mhta = MultiHeadThreatAttention(
            input_dim=input_dim, num_heads=num_heads, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(input_dim)

        self.ffn = nn.Sequential(
            nn.Linear(input_dim, ffn_hidden_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(ffn_hidden_dim, input_dim),
            nn.Dropout(p=self.dropout_rate),
        )
        self.norm2 = nn.LayerNorm(input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for Context Refinement Block.

        Parameters
        ----------
        x : torch.Tensor
            Input features of shape (B, ..., input_dim).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            - Refined features of shape (B, ..., input_dim).
            - Consolidated attention weights of shape (B, ..., input_dim).
        """
        attn_out, weights = self.mhta(x)

        if self.use_residual:
            x_attn = self.norm1(x + attn_out)
        else:
            x_attn = self.norm1(attn_out)

        ffn_out = self.ffn(x_attn)

        if self.use_residual:
            output = self.norm2(x_attn + ffn_out)
        else:
            output = self.norm2(ffn_out)

        return output, weights


class ThreatMetricsCalculator:
    """
    Threat Importance Metrics Calculator.

    Calculates threat interpretability metrics from the attention weights probability distribution:
    - Attention Entropy: Shannon entropy H(a) = -∑ a_d log2(a_d + ε)
    - Maximum Attention Score: max(a)
    - Average Attention Score: mean(a) = 1 / D
    - Feature Importance Ranking: Sorted top-K feature indices by weight
    - Refinement Confidence Score: Normalized inverse entropy 1 - (H(a) / log2(D)) in [0.0, 1.0]
    """

    @staticmethod
    def calculate_metrics(attn_weights: torch.Tensor, top_k: int = 5) -> Dict[str, Any]:
        """
        Computes threat attention metrics and rankings.

        Parameters
        ----------
        attn_weights : torch.Tensor
            Attention weights tensor of shape (B, ..., D) where sum(dim=-1) == 1.0.
        top_k : int, default=5
            Number of top threat feature indices to include in ranking.

        Returns
        -------
        Dict[str, Any]
            Metrics dictionary for visualization.
        """
        with torch.no_grad():
            w = attn_weights.detach()
            dim = w.shape[-1]
            eps = 1e-12

            # Flatten batch/sequence dimensions to calculate aggregate metrics
            w_flat = w.view(-1, dim)

            # Shannon Entropy H(a) in bits
            entropy_per_sample = -torch.sum(w_flat * torch.log2(w_flat + eps), dim=-1)
            mean_entropy = float(entropy_per_sample.mean().item())

            max_score = float(w_flat.max(dim=-1).values.mean().item())
            avg_score = float(w_flat.mean().item())

            # Maximum entropy for uniform distribution = log2(D)
            max_possible_entropy = math.log2(dim) if dim > 1 else 1.0
            confidence_score = max(0.0, min(1.0, 1.0 - (mean_entropy / max_possible_entropy)))

            # Feature Importance Ranking (average weight per channel across batch)
            mean_weights_per_channel = w_flat.mean(dim=0)
            top_indices = torch.topk(mean_weights_per_channel, k=min(top_k, dim)).indices.tolist()

            return {
                "attention_entropy": round(mean_entropy, 4),
                "maximum_attention_score": round(max_score, 4),
                "average_attention_score": round(avg_score, 4),
                "feature_importance_ranking": top_indices,
                "refinement_confidence_score": round(confidence_score, 4),
            }
