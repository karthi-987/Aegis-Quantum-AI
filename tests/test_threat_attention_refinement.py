"""
Comprehensive PyTorch Unit & Integration Tests for Task 3.7 — Threat Attention Refinement (TAR).
"""

import pytest
import torch

from app.ai.embeddings.feature_embedding import FeatureEmbedding
from app.ai.transformer.transformer_encoder import TransformerEncoder
from app.ai.compression.adaptive_feature_compression import AdaptiveFeatureCompression
from app.ai.quantum.quantum_feature_encoder import QuantumFeatureEncoder
from app.ai.quantum.variational_quantum_circuit import VariationalQuantumCircuit
from app.ai.fusion.residual_hybrid_fusion import ResidualHybridFusion
from app.ai.attention.attention_gate import ThreatAttentionGate, MultiHeadThreatAttention
from app.ai.attention.attention_utils import ThreatMetricsCalculator
from app.ai.attention.threat_attention_refinement import ThreatAttentionRefinement


def test_tar_output_shape_2d_and_3d():
    """
    1. Test: Verifies TAR output tensor shape for 2D (B, D) and 3D (B, S, D) inputs.
    """
    input_dim = 64
    tar = ThreatAttentionRefinement(input_dim=input_dim, num_heads=4)

    # 2D Input
    x_2d = torch.randn(16, input_dim)
    out_2d = tar(x_2d)
    assert out_2d.shape == (16, input_dim), f"Expected (16, {input_dim}), got {out_2d.shape}."

    # 3D Input
    x_3d = torch.randn(16, 5, input_dim)
    out_3d = tar(x_3d)
    assert out_3d.shape == (16, 5, input_dim), f"Expected (16, 5, {input_dim}), got {out_3d.shape}."


def test_attention_weights_sum_to_one():
    """
    2. Test: Verifies Softmax attention weights sum to 1.0 across the last dimension.
    """
    tag = ThreatAttentionGate(input_dim=64)
    x = torch.randn(8, 5, 64)

    _, weights = tag(x)

    assert weights.shape == (8, 5, 64)
    sum_weights = weights.sum(dim=-1)
    assert torch.allclose(sum_weights, torch.ones_like(sum_weights), atol=1e-5), (
        "Attention weights must sum to 1.0 across the feature dimension."
    )


def test_multi_head_attention_execution():
    """
    3. Test: Verifies multi-head execution across 4 heads (head_dim=16).
    """
    mhta = MultiHeadThreatAttention(input_dim=64, num_heads=4)
    x = torch.randn(4, 10, 64)

    out, weights = mhta(x)

    assert out.shape == (4, 10, 64)
    assert weights.shape == (4, 10, 64)


def test_tar_residual_mode_toggle():
    """
    4. Test: Verifies behavior with use_residual=True vs use_residual=False.
    """
    x = torch.randn(8, 64)

    tar_res = ThreatAttentionRefinement(input_dim=64, num_heads=4, use_residual=True)
    tar_no_res = ThreatAttentionRefinement(input_dim=64, num_heads=4, use_residual=False)

    out_res = tar_res(x)
    out_no_res = tar_no_res(x)

    assert out_res.shape == (8, 64)
    assert out_no_res.shape == (8, 64)


def test_tar_different_batch_sizes():
    """
    5. Test: Verifies TAR execution across batch sizes B=1, B=8, B=64.
    """
    tar = ThreatAttentionRefinement(input_dim=64, num_heads=4)

    for batch_size in [1, 8, 64]:
        x = torch.randn(batch_size, 4, 64)
        out = tar(x)
        assert out.shape == (batch_size, 4, 64)


def test_tar_variable_sequence_lengths():
    """
    6. Test: Verifies TAR execution across sequence lengths S=1, S=10, S=50.
    """
    tar = ThreatAttentionRefinement(input_dim=64, num_heads=4)

    for seq_len in [1, 10, 50]:
        x = torch.randn(8, seq_len, 64)
        out = tar(x)
        assert out.shape == (8, seq_len, 64)


def test_tar_gradient_flow():
    """
    7. Test: Verifies gradient backpropagation through all TAR parameters.
    """
    tar = ThreatAttentionRefinement(input_dim=64, num_heads=4)
    x = torch.randn(4, 5, 64, requires_grad=True)

    out, weights, metrics = tar(x, return_attention=True, return_metrics=True)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None and x.grad.shape == (4, 5, 64), "Input gradient missing."
    for name, param in tar.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient missing for {name}"


def test_threat_metrics_generation():
    """
    8. Test: Verifies complete threat metrics calculation output.
    """
    tar = ThreatAttentionRefinement(input_dim=64, num_heads=4, return_metrics=True)
    x = torch.randn(8, 5, 64)

    _, metrics = tar(x)

    required_keys = [
        "attention_entropy",
        "maximum_attention_score",
        "average_attention_score",
        "feature_importance_ranking",
        "refinement_confidence_score",
    ]
    for key in required_keys:
        assert key in metrics, f"Metrics missing required key '{key}'."

    assert metrics["attention_entropy"] >= 0.0
    assert 0.0 <= metrics["maximum_attention_score"] <= 1.0
    assert len(metrics["feature_importance_ranking"]) == 5
    assert 0.0 <= metrics["refinement_confidence_score"] <= 1.0


def test_tar_invalid_constructor_parameters():
    """
    9. Test: Verifies invalid parameters raise descriptive exceptions.
    """
    # Non-positive input_dim
    with pytest.raises(ValueError, match="input_dim must be a positive integer"):
        ThreatAttentionRefinement(input_dim=0, num_heads=4)

    # Non-positive num_heads
    with pytest.raises(ValueError, match="num_heads must be a positive integer"):
        ThreatAttentionRefinement(input_dim=64, num_heads=-1)

    # input_dim not divisible by num_heads
    with pytest.raises(ValueError, match="must be divisible by num_heads"):
        ThreatAttentionRefinement(input_dim=64, num_heads=5)

    # Invalid dropout
    with pytest.raises(ValueError, match="dropout must be a float between 0.0 and 1.0"):
        ThreatAttentionRefinement(input_dim=64, num_heads=4, dropout=1.5)


def test_tar_invalid_forward_inputs():
    """
    10. Test: Verifies invalid forward inputs raise descriptive exceptions.
    """
    tar = ThreatAttentionRefinement(input_dim=64, num_heads=4)

    # Non-tensor input
    with pytest.raises(TypeError, match="Expected input x to be torch.Tensor"):
        tar([[1.0] * 64])

    # 1D tensor
    with pytest.raises(ValueError, match="Expected 2D"):
        tar(torch.randn(64))

    # Feature dimension mismatch
    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        tar(torch.randn(4, 5, 32))


def test_tar_deterministic_eval_mode():
    """
    11. Test: Verifies evaluation mode produces deterministic outputs.
    """
    tar = ThreatAttentionRefinement(input_dim=64, num_heads=4, dropout=0.3)
    tar.eval()

    x = torch.randn(8, 5, 64)
    with torch.no_grad():
        out1 = tar(x)
        out2 = tar(x)

    assert torch.equal(out1, out2)


def test_tar_numerical_stability():
    """
    12. Test: Verifies numerical stability with large input tensors (no NaNs or Infs).
    """
    tar = ThreatAttentionRefinement(input_dim=64, num_heads=4)
    x = torch.randn(8, 5, 64) * 100.0

    out = tar(x)

    assert not torch.isnan(out).any(), "Output contains NaN."
    assert not torch.isinf(out).any(), "Output contains Inf."


def test_integration_rhf_with_tar():
    """
    13. Integration Test: ResidualHybridFusion -> ThreatAttentionRefinement.
    """
    rhf = ResidualHybridFusion(classical_dim=64, quantum_dim=8, fusion_dim=64)
    tar = ThreatAttentionRefinement(input_dim=64, num_heads=4)

    c = torch.randn(8, 64)
    q = torch.randn(8, 8)

    fused = rhf(c, q)                     # (8, 64)
    refined, weights, metrics = tar(fused, return_attention=True, return_metrics=True) # (8, 64)

    assert fused.shape == (8, 64)
    assert refined.shape == (8, 64)
    assert weights.shape == (8, 64)
    assert "attention_entropy" in metrics


def test_full_7stage_complete_pipeline_architecture():
    """
    14. Full 7-Stage End-to-End Quantum-Classical AI Architecture Integration Test:

        Stage 1: FeatureEmbedding (40 -> 128)
            ↓
        Stage 2: TransformerEncoder (128 -> 128)
            ↓
        Stage 3: AdaptiveFeatureCompression (128 -> 64)
            ↓
        Stage 4: QuantumFeatureEncoder (64 -> 8 qubits)
            ↓
        Stage 5: VariationalQuantumCircuit (8 qubits -> 8 quantum features)
            ↓
        Stage 6: ResidualHybridFusion (Classical 64 + Quantum 8 -> Fused 64)
            ↓
        Stage 7: ThreatAttentionRefinement (Fused 64 -> Refined 64)

        Verifies complete end-to-end execution of the full Aegis Quantum AI deep learning pipeline!
    """
    batch_size = 16
    raw_features = 40
    embed_dim = 128
    compressed_dim = 64
    qubits = 8
    fusion_dim = 64

    # Instantiate all 7 pipeline stages
    stage1 = FeatureEmbedding(input_dim=raw_features, embedding_dim=embed_dim)
    stage2 = TransformerEncoder(embedding_dim=embed_dim, num_heads=8, num_layers=2)
    stage3 = AdaptiveFeatureCompression(input_dim=embed_dim, compressed_dim=compressed_dim)
    stage4 = QuantumFeatureEncoder(input_dim=compressed_dim, num_qubits=qubits, encoding_method="angle")
    stage5 = VariationalQuantumCircuit(num_qubits=qubits, num_layers=2)
    stage6 = ResidualHybridFusion(classical_dim=compressed_dim, quantum_dim=qubits, fusion_dim=fusion_dim)
    stage7 = ThreatAttentionRefinement(input_dim=fusion_dim, num_heads=4)

    # Raw input dataset batch
    raw_input = torch.randn(batch_size, raw_features)

    # Execute complete 7-stage forward pass
    e1 = stage1(raw_input)                                              # (16, 128)
    e2 = stage2(e1)                                                     # (16, 1, 128)
    e3 = stage3(e2)                                                     # (16, 1, 64)
    q_params, qfe_meta = stage4(e3)                                     # Rx, Ry, Rz: (16, 1, 8)
    q_features, vqc_meta = stage5(q_params)                             # (16, 1, 8)
    fused_features, gate, conf_meta = stage6(
        e3, q_features, return_gate=True, return_confidence=True
    )                                                                   # (16, 1, 64)
    refined_features, attn_map, threat_metrics = stage7(
        fused_features, return_attention=True, return_metrics=True
    )                                                                   # (16, 1, 64)

    assert e1.shape == (batch_size, embed_dim)
    assert e2.shape == (batch_size, 1, embed_dim)
    assert e3.shape == (batch_size, 1, compressed_dim)
    assert q_features.shape == (batch_size, 1, qubits)
    assert fused_features.shape == (batch_size, 1, fusion_dim)
    assert refined_features.shape == (batch_size, 1, fusion_dim), (
        f"Expected final refined shape {(batch_size, 1, fusion_dim)}, got {refined_features.shape}."
    )

    assert "attention_entropy" in threat_metrics
    assert "refinement_confidence_score" in threat_metrics
    assert "feature_importance_ranking" in threat_metrics
