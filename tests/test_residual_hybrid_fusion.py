"""
Comprehensive PyTorch & PennyLane Unit & Integration Tests for Task 3.6 — Residual Hybrid Fusion (RHF).
"""

import pytest
import torch

from app.ai.embeddings.feature_embedding import FeatureEmbedding
from app.ai.transformer.transformer_encoder import TransformerEncoder
from app.ai.compression.adaptive_feature_compression import AdaptiveFeatureCompression
from app.ai.quantum.quantum_feature_encoder import QuantumFeatureEncoder
from app.ai.quantum.variational_quantum_circuit import VariationalQuantumCircuit
from app.ai.fusion.fusion_gate import FusionGate
from app.ai.fusion.fusion_utils import FusionConfidenceCalculator
from app.ai.fusion.residual_hybrid_fusion import ResidualHybridFusion


def test_rhf_output_tensor_shape_default():
    """
    1. Test: Verifies output shape for default fusion (classical=64, quantum=8 -> fused=64).
    """
    batch_size = 16
    classical_dim = 64
    quantum_dim = 8
    fusion_dim = 64

    rhf = ResidualHybridFusion(
        classical_dim=classical_dim, quantum_dim=quantum_dim, fusion_dim=fusion_dim
    )
    c_features = torch.randn(batch_size, classical_dim)
    q_features = torch.randn(batch_size, quantum_dim)

    fused = rhf(c_features, q_features)
    assert fused.shape == (batch_size, fusion_dim), f"Expected shape {(batch_size, fusion_dim)}, got {fused.shape}."


def test_fusion_gate_values_bounded_in_zero_to_one():
    """
    2. Test: Verifies fusion gate output values are strictly bounded in [0.0, 1.0].
    """
    gate_net = FusionGate(classical_dim=128, quantum_dim=8, fusion_dim=64)
    c = torch.randn(10, 128)
    q = torch.randn(10, 8)

    c_p, q_p, gate = gate_net(c, q)

    assert c_p.shape == (10, 64)
    assert q_p.shape == (10, 64)
    assert gate.shape == (10, 64)
    assert (gate >= 0.0).all() and (gate <= 1.0).all(), "Gate values must be bounded in [0.0, 1.0]."


def test_rhf_residual_mode_toggle():
    """
    3. Test: Verifies behavior with use_residual=True vs use_residual=False.
    """
    c = torch.randn(8, 64)
    q = torch.randn(8, 8)

    rhf_res = ResidualHybridFusion(classical_dim=64, quantum_dim=8, fusion_dim=64, use_residual=True)
    rhf_no_res = ResidualHybridFusion(classical_dim=64, quantum_dim=8, fusion_dim=64, use_residual=False)

    out_res = rhf_res(c, q)
    out_no_res = rhf_no_res(c, q)

    assert out_res.shape == (8, 64)
    assert out_no_res.shape == (8, 64)
    assert hasattr(rhf_res, "residual_pathway")
    assert not hasattr(rhf_no_res, "residual_pathway")


def test_rhf_different_batch_sizes():
    """
    4. Test: Verifies RHF execution across batch sizes B=1, B=8, B=16.
    """
    rhf = ResidualHybridFusion(classical_dim=32, quantum_dim=8, fusion_dim=32)

    for batch_size in [1, 8, 16]:
        c = torch.randn(batch_size, 32)
        q = torch.randn(batch_size, 8)
        out = rhf(c, q)
        assert out.shape == (batch_size, 32)


def test_rhf_different_feature_dimensions():
    """
    5. Test: Verifies RHF execution across different feature dimensions.
    """
    rhf1 = ResidualHybridFusion(classical_dim=128, quantum_dim=16, fusion_dim=64)
    c1 = torch.randn(4, 128)
    q1 = torch.randn(4, 16)
    out1 = rhf1(c1, q1)
    assert out1.shape == (4, 64)

    rhf2 = ResidualHybridFusion(classical_dim=32, quantum_dim=4, fusion_dim=16)
    c2 = torch.randn(2, 32)
    q2 = torch.randn(2, 4)
    out2 = rhf2(c2, q2)
    assert out2.shape == (2, 16)


def test_rhf_gradient_propagation():
    """
    6. Test: Verifies gradient backpropagation through both classical and quantum inputs.
    """
    rhf = ResidualHybridFusion(classical_dim=64, quantum_dim=8, fusion_dim=64)
    c = torch.randn(4, 64, requires_grad=True)
    q = torch.randn(4, 8, requires_grad=True)

    out, gate, conf = rhf(c, q, return_gate=True, return_confidence=True)
    loss = out.sum()
    loss.backward()

    assert c.grad is not None and c.grad.shape == (4, 64), "Classical input gradient missing."
    assert q.grad is not None and q.grad.shape == (4, 8), "Quantum input gradient missing."


def test_rhf_confidence_metadata():
    """
    7. Test: Verifies fusion confidence score calculator metadata output.
    """
    rhf = ResidualHybridFusion(classical_dim=64, quantum_dim=8, fusion_dim=64, return_confidence=True)
    c = torch.randn(8, 64)
    q = torch.randn(8, 8)

    _, conf = rhf(c, q)

    required_keys = ["classical_contribution", "quantum_contribution", "fusion_stability_score"]
    for key in required_keys:
        assert key in conf, f"Confidence metadata missing key '{key}'."

    assert 0.0 <= conf["classical_contribution"] <= 1.0
    assert 0.0 <= conf["quantum_contribution"] <= 1.0
    assert 0.0 <= conf["fusion_stability_score"] <= 1.0


def test_rhf_invalid_constructor_parameters():
    """
    8. Test: Verifies invalid constructor parameters raise descriptive exceptions.
    """
    # Non-positive classical_dim
    with pytest.raises(ValueError, match="classical_dim must be a positive integer"):
        ResidualHybridFusion(classical_dim=0, quantum_dim=8)

    # Non-positive quantum_dim
    with pytest.raises(ValueError, match="quantum_dim must be a positive integer"):
        ResidualHybridFusion(classical_dim=64, quantum_dim=-2)

    # Non-positive fusion_dim
    with pytest.raises(ValueError, match="fusion_dim must be a positive integer"):
        ResidualHybridFusion(classical_dim=64, quantum_dim=8, fusion_dim=0)

    # Invalid dropout
    with pytest.raises(ValueError, match="dropout must be a float between 0.0 and 1.0"):
        ResidualHybridFusion(classical_dim=64, quantum_dim=8, dropout=1.5)


def test_rhf_invalid_tensor_inputs_and_shape_mismatch():
    """
    9. Test: Verifies invalid inputs or batch shape mismatches raise descriptive exceptions.
    """
    rhf = ResidualHybridFusion(classical_dim=64, quantum_dim=8)

    # Non-tensor classical input
    with pytest.raises(TypeError, match="must be torch.Tensor instances"):
        rhf([1.0] * 64, torch.randn(4, 8))

    # Batch size mismatch
    with pytest.raises(ValueError, match="Batch/Sequence shape mismatch"):
        rhf(torch.randn(4, 64), torch.randn(8, 8))

    # Classical dimension mismatch
    with pytest.raises(ValueError, match="Classical feature dimension mismatch"):
        rhf(torch.randn(4, 32), torch.randn(4, 8))


def test_rhf_deterministic_eval_mode():
    """
    10. Test: Verifies evaluation mode produces deterministic outputs.
    """
    rhf = ResidualHybridFusion(classical_dim=64, quantum_dim=8, dropout=0.3)
    rhf.eval()

    c = torch.randn(8, 64)
    q = torch.randn(8, 8)

    with torch.no_grad():
        out1 = rhf(c, q)
        out2 = rhf(c, q)

    assert torch.equal(out1, out2)


def test_rhf_numerical_stability():
    """
    11. Test: Verifies numerical stability (no NaNs or Infs) with large feature inputs.
    """
    rhf = ResidualHybridFusion(classical_dim=64, quantum_dim=8)
    c = torch.randn(8, 64) * 100.0
    q = torch.randn(8, 8) * 100.0

    out = rhf(c, q)

    assert not torch.isnan(out).any(), "Output contains NaN."
    assert not torch.isinf(out).any(), "Output contains Inf."


def test_full_6stage_complete_architecture_integration():
    """
    12. Complete 6-Stage Quantum-Classical Deep Learning Architecture Integration Test:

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

        Verifies complete end-to-end execution of the entire Aegis Quantum AI feature pipeline!
    """
    batch_size = 16
    raw_features = 40
    embed_dim = 128
    compressed_dim = 64
    qubits = 8
    fusion_dim = 64

    # Stage 1: Feature Embedding
    l1_embed = FeatureEmbedding(input_dim=raw_features, embedding_dim=embed_dim)

    # Stage 2: Custom Transformer Encoder
    l2_trans = TransformerEncoder(embedding_dim=embed_dim, num_heads=8, num_layers=2)

    # Stage 3: Adaptive Feature Compression
    l3_afc = AdaptiveFeatureCompression(input_dim=embed_dim, compressed_dim=compressed_dim)

    # Stage 4: Quantum Feature Encoder
    l4_qfe = QuantumFeatureEncoder(input_dim=compressed_dim, num_qubits=qubits, encoding_method="angle")

    # Stage 5: Variational Quantum Circuit
    l5_vqc = VariationalQuantumCircuit(num_qubits=qubits, num_layers=2)

    # Stage 6: Residual Hybrid Fusion
    l6_rhf = ResidualHybridFusion(
        classical_dim=compressed_dim,
        quantum_dim=qubits,
        fusion_dim=fusion_dim,
        use_residual=True,
    )

    # Raw input dataset batch
    raw_input = torch.randn(batch_size, raw_features)

    # Execute full 6-stage architecture forward pass
    e1 = l1_embed(raw_input)                                         # (16, 128)
    e2 = l2_trans(e1)                                               # (16, 1, 128)
    e3 = l3_afc(e2)                                                 # (16, 1, 64)
    q_params, qfe_meta = l4_qfe(e3)                                 # Rx, Ry, Rz: (16, 1, 8)
    q_features, vqc_meta = l5_vqc(q_params)                         # (16, 1, 8)
    fused_features, gate, conf = l6_rhf(
        e3, q_features, return_gate=True, return_confidence=True
    )                                                               # (16, 1, 64)

    assert e1.shape == (batch_size, embed_dim)
    assert e2.shape == (batch_size, 1, embed_dim)
    assert e3.shape == (batch_size, 1, compressed_dim)
    assert q_features.shape == (batch_size, 1, qubits)
    assert fused_features.shape == (batch_size, 1, fusion_dim)
    assert gate.shape == (batch_size, 1, fusion_dim)

    assert "classical_contribution" in conf
    assert "quantum_contribution" in conf
    assert "fusion_stability_score" in conf
