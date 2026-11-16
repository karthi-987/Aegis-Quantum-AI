"""
Comprehensive PyTorch Unit & Integration Tests for Task 3.8 — Intelligent Threat Classification Head (ITCH).
"""

import pytest
import torch

from app.ai.embeddings.feature_embedding import FeatureEmbedding
from app.ai.transformer.transformer_encoder import TransformerEncoder
from app.ai.compression.adaptive_feature_compression import AdaptiveFeatureCompression
from app.ai.quantum.quantum_feature_encoder import QuantumFeatureEncoder
from app.ai.quantum.variational_quantum_circuit import VariationalQuantumCircuit
from app.ai.fusion.residual_hybrid_fusion import ResidualHybridFusion
from app.ai.attention.threat_attention_refinement import ThreatAttentionRefinement
from app.ai.classifier.confidence_estimator import ConfidenceEstimator
from app.ai.classifier.intelligent_classifier import IntelligentThreatClassifier


def test_itch_output_logits_shape_default():
    """
    1. Test: Verifies output logits shape (batch_size, num_classes) for 2D and 3D inputs.
    """
    input_dim = 64
    num_classes = 5
    clf = IntelligentThreatClassifier(input_dim=input_dim, num_classes=num_classes)

    # 2D Input
    x_2d = torch.randn(16, input_dim)
    logits_2d = clf(x_2d)
    assert logits_2d.shape == (16, num_classes), f"Expected (16, {num_classes}), got {logits_2d.shape}."

    # 3D Input (Mean pooled across S)
    x_3d = torch.randn(16, 4, input_dim)
    logits_3d = clf(x_3d)
    assert logits_3d.shape == (16, num_classes), f"Expected (16, {num_classes}), got {logits_3d.shape}."


def test_probabilities_sum_to_one():
    """
    2. Test: Verifies Softmax probabilities sum to 1.0 across class dimension.
    """
    clf = IntelligentThreatClassifier(input_dim=64, num_classes=5, return_probabilities=True)
    x = torch.randn(8, 64)

    logits, probs = clf(x)

    assert probs.shape == (8, 5)
    sum_probs = probs.sum(dim=-1)
    assert torch.allclose(sum_probs, torch.ones_like(sum_probs), atol=1e-5), (
        "Softmax probabilities must sum to 1.0 across classes."
    )


def test_confidence_estimator_metrics():
    """
    3. Test: Verifies confidence estimator metric values (entropy, margin, confidence level).
    """
    logits = torch.tensor([5.0, 1.0, 0.2, 0.1, 0.05])
    conf = ConfidenceEstimator.estimate_confidence(logits)

    assert conf["predicted_class"] == 0
    assert 0.0 <= conf["max_probability"] <= 1.0
    assert conf["margin_score"] > 0.0
    assert conf["confidence_level"] in ["HIGH", "MEDIUM", "LOW"]
    assert conf["reliability_indicator"] in ["STABLE", "UNSTABLE"]


def test_binary_classification_mode():
    """
    4. Test: Verifies binary classification mode (num_classes=2).
    """
    clf = IntelligentThreatClassifier(input_dim=64, num_classes=2, return_probabilities=True)
    x = torch.randn(10, 64)

    logits, probs = clf(x)

    assert logits.shape == (10, 2)
    assert probs.shape == (10, 2)


def test_multiclass_classification_modes():
    """
    5. Test: Verifies multi-class classification mode for C=5 and C=10 classes.
    """
    for n_cls in [5, 10]:
        clf = IntelligentThreatClassifier(input_dim=64, num_classes=n_cls)
        x = torch.randn(4, 64)
        logits = clf(x)
        assert logits.shape == (4, n_cls)


def test_different_batch_sizes():
    """
    6. Test: Verifies classification execution across batch sizes B=1, B=8, B=32.
    """
    clf = IntelligentThreatClassifier(input_dim=64, num_classes=5)

    for batch_size in [1, 8, 32]:
        x = torch.randn(batch_size, 64)
        logits = clf(x)
        assert logits.shape == (batch_size, 5)


def test_gradient_propagation():
    """
    7. Test: Verifies gradient backpropagation through classification network weights.
    """
    clf = IntelligentThreatClassifier(input_dim=64, hidden_dim=128, num_classes=5)
    x = torch.randn(4, 64, requires_grad=True)

    logits = clf(x)
    loss = logits.sum()
    loss.backward()

    assert x.grad is not None and x.grad.shape == (4, 64), "Input gradient missing."
    for name, param in clf.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient missing for {name}"


def test_prediction_metadata_generation():
    """
    8. Test: Verifies prediction metadata dictionary contains all required fields.
    """
    clf = IntelligentThreatClassifier(input_dim=64, num_classes=5, return_metadata=True)
    x = torch.randn(8, 64)

    logits, meta = clf(x)

    required_keys = [
        "predicted_class",
        "prediction_probability",
        "confidence",
        "confidence_level",
        "entropy",
        "normalized_entropy",
        "margin_score",
        "risk_score",
        "reliability_indicator",
        "top_3_predictions",
        "logits",
        "inference_timestamp",
        "inference_time_ms",
        "model_version",
        "prediction_id",
    ]

    for key in required_keys:
        assert key in meta, f"Metadata missing required key '{key}'."

    assert meta["model_version"] == "v1.0-Research"
    assert meta["prediction_id"].startswith("pred-")
    assert len(meta["top_3_predictions"]) == 3


def test_invalid_constructor_parameters():
    """
    9. Test: Verifies invalid constructor parameters raise descriptive exceptions.
    """
    # Non-positive input_dim
    with pytest.raises(ValueError, match="input_dim must be a positive integer"):
        IntelligentThreatClassifier(input_dim=0)

    # Non-positive hidden_dim
    with pytest.raises(ValueError, match="hidden_dim must be a positive integer"):
        IntelligentThreatClassifier(hidden_dim=-1)

    # Non-positive num_classes
    with pytest.raises(ValueError, match="num_classes must be a positive integer"):
        IntelligentThreatClassifier(num_classes=0)

    # Invalid dropout
    with pytest.raises(ValueError, match="dropout must be a float between 0.0 and 1.0"):
        IntelligentThreatClassifier(dropout=1.2)


def test_invalid_forward_inputs():
    """
    10. Test: Verifies invalid forward input tensors raise descriptive exceptions.
    """
    clf = IntelligentThreatClassifier(input_dim=64)

    # Non-tensor input
    with pytest.raises(TypeError, match="Expected input x to be torch.Tensor"):
        clf([1.0] * 64)

    # 1D tensor
    with pytest.raises(ValueError, match="Expected 2D"):
        clf(torch.randn(64))

    # Dimension mismatch
    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        clf(torch.randn(4, 32))


def test_numerical_stability():
    """
    11. Test: Verifies numerical stability with large input feature values (no NaNs or Infs).
    """
    clf = IntelligentThreatClassifier(input_dim=64, num_classes=5)
    x = torch.randn(8, 64) * 100.0

    logits = clf(x)

    assert not torch.isnan(logits).any(), "Logits contain NaN."
    assert not torch.isinf(logits).any(), "Logits contain Inf."


def test_top_3_predictions_ranking():
    """
    12. Test: Verifies top-3 predictions ranking correctness.
    """
    clf = IntelligentThreatClassifier(input_dim=64, num_classes=5, return_metadata=True)
    x = torch.randn(1, 64)

    _, meta = clf(x)

    top3 = meta["top_3_predictions"]
    assert len(top3) == 3
    assert top3[0]["probability"] >= top3[1]["probability"]
    assert top3[1]["probability"] >= top3[2]["probability"]


def test_deterministic_eval_mode():
    """
    13. Test: Verifies evaluation mode produces deterministic outputs.
    """
    clf = IntelligentThreatClassifier(input_dim=64, dropout=0.3)
    clf.eval()

    x = torch.randn(8, 64)
    with torch.no_grad():
        out1 = clf(x)
        out2 = clf(x)

    assert torch.equal(out1, out2)


def test_full_8stage_complete_architecture_integration():
    """
    14. Full 8-Stage Complete Aegis Quantum AI Architecture Integration Test:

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
            ↓
        Stage 8: IntelligentThreatClassifier (Refined 64 -> Logits 5 + Probabilities + Metadata)

        Verifies end-to-end execution of the complete Aegis Quantum AI architecture!
    """
    batch_size = 16
    raw_features = 40
    embed_dim = 128
    compressed_dim = 64
    qubits = 8
    fusion_dim = 64
    num_classes = 5

    # Instantiate all 8 pipeline stages
    s1_embed = FeatureEmbedding(input_dim=raw_features, embedding_dim=embed_dim)
    s2_trans = TransformerEncoder(embedding_dim=embed_dim, num_heads=8, num_layers=2)
    s3_afc = AdaptiveFeatureCompression(input_dim=embed_dim, compressed_dim=compressed_dim)
    s4_qfe = QuantumFeatureEncoder(input_dim=compressed_dim, num_qubits=qubits, encoding_method="angle")
    s5_vqc = VariationalQuantumCircuit(num_qubits=qubits, num_layers=2)
    s6_rhf = ResidualHybridFusion(classical_dim=compressed_dim, quantum_dim=qubits, fusion_dim=fusion_dim)
    s7_tar = ThreatAttentionRefinement(input_dim=fusion_dim, num_heads=4)
    s8_itch = IntelligentThreatClassifier(input_dim=fusion_dim, num_classes=num_classes)

    # Raw input dataset batch
    raw_input = torch.randn(batch_size, raw_features)

    # Full 8-stage forward execution
    e1 = s1_embed(raw_input)                                                         # (16, 128)
    e2 = s2_trans(e1)                                                                # (16, 1, 128)
    e3 = s3_afc(e2)                                                                  # (16, 1, 64)
    q_params, qfe_meta = s4_qfe(e3)                                                  # Rx, Ry, Rz: (16, 1, 8)
    q_features, vqc_meta = s5_vqc(q_params)                                          # (16, 1, 8)
    fused_features, gate, conf_meta = s6_rhf(
        e3, q_features, return_gate=True, return_confidence=True
    )                                                                                # (16, 1, 64)
    refined_features, attn_map, threat_metrics = s7_tar(
        fused_features, return_attention=True, return_metrics=True
    )                                                                                # (16, 1, 64)
    logits, probabilities, metadata = s8_itch(
        refined_features, return_probabilities=True, return_metadata=True
    )                                                                                # (16, 5)

    assert e1.shape == (batch_size, embed_dim)
    assert e2.shape == (batch_size, 1, embed_dim)
    assert e3.shape == (batch_size, 1, compressed_dim)
    assert q_features.shape == (batch_size, 1, qubits)
    assert fused_features.shape == (batch_size, 1, fusion_dim)
    assert refined_features.shape == (batch_size, 1, fusion_dim)

    assert logits.shape == (batch_size, num_classes)
    assert probabilities.shape == (batch_size, num_classes)
    assert torch.allclose(probabilities.sum(dim=-1), torch.ones(batch_size), atol=1e-5)

    assert "predicted_class" in metadata
    assert "prediction_probability" in metadata
    assert "confidence" in metadata
    assert "confidence_level" in metadata
    assert "risk_score" in metadata
    assert "top_3_predictions" in metadata
