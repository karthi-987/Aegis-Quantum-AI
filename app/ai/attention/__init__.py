"""
Attention Package for Aegis Quantum AI (Task 3.7).

Provides Threat Attention Refinement (TAR), ThreatAttentionGate, and ThreatMetricsCalculator modules.
"""

from app.ai.attention.attention_gate import ThreatAttentionGate, MultiHeadThreatAttention
from app.ai.attention.attention_utils import ContextRefinementBlock, ThreatMetricsCalculator
from app.ai.attention.threat_attention_refinement import ThreatAttentionRefinement

__all__ = [
    "ThreatAttentionGate",
    "MultiHeadThreatAttention",
    "ContextRefinementBlock",
    "ThreatMetricsCalculator",
    "ThreatAttentionRefinement",
]
