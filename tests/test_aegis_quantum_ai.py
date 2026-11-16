"""
Comprehensive PyTorch Unit & Integration Tests for Task 3.9 — Aegis Quantum AI Complete Model Assembly.
"""

import os
import tempfile
import pytest
import torch

from app.ai.model.model_config import AegisModelConfig
from app.ai.model.model_factory import AegisModelFactory
from app.ai.model.checkpoint import CheckpointManager
from app.ai.model.aegis_quantum_ai import AegisQuantumAI


def test_successful_model_creation_default():
    """
    1. Test: Verifies successful instantiation of AegisQuantumAI model with default config.
    """
    model = AegisQuantumAI()
    assert model is not None
    assert model.config.input_dim == 40
    assert model.config.num_qubits == 8
    assert model.config.num_classes == 5
    assert model.parameter_count() > 0


def test_successful_forward_pass_outputs():
    """
    2. Test: Verifies forward pass returns logits, probabilities, and metadata.
    """
    model = AegisQuantumAI()
    x = torch.randn(16, 40)

    logits, probs, meta = model(x, return_metadata=True)

    assert logits.shape == (16, 5)
    assert probs.shape == (16, 5)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(16), atol=1e-5)
    assert "predicted_class" in meta
    assert "total_pipeline_inference_time_ms" in meta


def test_intermediate_outputs_dictionary():
    """
    3. Test: Verifies return_intermediate=True collects tensors from all 8 stages.
    """
    model = AegisQuantumAI()
    x = torch.randn(4, 40)

    logits, probs, meta, intermediate = model(x, return_intermediate=True, return_metadata=True)

    required_stages = [
        "stage1_embedding",
        "stage2_transformer",
        "stage3_compression",
        "stage4_quantum_params",
        "stage5_quantum_features",
        "stage6_fused_features",
        "stage7_refined_features",
    ]
    for stage in required_stages:
        assert stage in intermediate, f"Intermediate dict missing '{stage}'."

    assert intermediate["stage1_embedding"].shape == (4, 128)
    assert intermediate["stage3_compression"].shape == (4, 1, 64)
    assert intermediate["stage5_quantum_features"].shape == (4, 1, 8)


def test_model_factory_presets():
    """
    4. Test: Verifies AegisModelFactory creates 'small', 'base', 'large', and 'research' models.
    """
    for preset in ["small", "base", "large", "research"]:
        model = AegisModelFactory.create_model(preset)
        assert model is not None
        assert model.config.embedding_dim == AegisModelFactory.PRESETS[preset]["embedding_dim"]
        assert model.config.num_qubits == AegisModelFactory.PRESETS[preset]["num_qubits"]


def test_checkpoint_save_and_load():
    """
    5. Test: Verifies CheckpointManager saves and loads model weights and metadata.
    """
    model = AegisQuantumAI()
    model.eval()
    x = torch.randn(2, 40)

    with torch.no_grad():
        orig_logits = model(x)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "aegis_test.pt")

        CheckpointManager.save_checkpoint(
            model=model,
            save_path=ckpt_path,
            epoch=5,
            best_val_score=0.985,
            extra_metadata={"experiment": "pytest"},
        )

        assert os.path.exists(ckpt_path)

        loaded_model, meta = CheckpointManager.load_checkpoint(ckpt_path)
        loaded_model.eval()

        with torch.no_grad():
            loaded_logits = loaded_model(x)

        assert torch.allclose(orig_logits, loaded_logits, atol=1e-5)
        assert meta["epoch"] == 5
        assert meta["best_val_score"] == 0.985
        assert meta["extra_metadata"]["experiment"] == "pytest"


def test_configuration_json_roundtrip():
    """
    6. Test: Verifies config save to JSON and load from JSON.
    """
    config = AegisModelConfig(input_dim=50, num_qubits=10, num_classes=3)

    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = os.path.join(tmpdir, "config.json")
        config.to_json_file(json_path)

        assert os.path.exists(json_path)

        loaded_config = AegisModelConfig.from_json_file(json_path)
        assert loaded_config.input_dim == 50
        assert loaded_config.num_qubits == 10
        assert loaded_config.num_classes == 3


def test_parameter_counting():
    """
    7. Test: Verifies total, trainable, quantum, and classical parameter counts.
    """
    model = AegisQuantumAI()

    total_p = model.parameter_count()
    trainable_p = model.trainable_parameter_count()
    quantum_p = model.quantum_parameter_count()
    classical_p = model.classical_parameter_count()

    assert total_p == trainable_p
    assert total_p == (quantum_p + classical_p)
    assert quantum_p == (model.config.quantum_layers * model.config.num_qubits * 3)


def test_freeze_and_unfreeze_quantum_layers():
    """
    8. Test: Verifies freeze_quantum_layers() and unfreeze_quantum_layers().
    """
    model = AegisQuantumAI()

    # Initial state
    assert all(p.requires_grad for p in model.vqc.parameters())

    # Freeze
    model.freeze_quantum_layers()
    assert all(not p.requires_grad for p in model.vqc.parameters())
    assert model.trainable_parameter_count() == model.classical_parameter_count()

    # Unfreeze
    model.unfreeze_quantum_layers()
    assert all(p.requires_grad for p in model.vqc.parameters())


def test_freeze_and_unfreeze_transformer():
    """
    9. Test: Verifies freeze_transformer() and unfreeze_transformer().
    """
    model = AegisQuantumAI()

    model.freeze_transformer()
    assert all(not p.requires_grad for p in model.transformer_encoder.parameters())

    model.unfreeze_transformer()
    assert all(p.requires_grad for p in model.transformer_encoder.parameters())


def test_model_summary_formatting():
    """
    10. Test: Verifies summary() returns formatted ASCII table containing key layers.
    """
    model = AegisQuantumAI()
    summary_str = model.summary()

    assert "AEGIS QUANTUM AI — HYBRID MODEL SUMMARY" in summary_str
    assert "1. FeatureEmbedding" in summary_str
    assert "5. VariationalQuantumCircuit" in summary_str
    assert "8. IntelligentClassifier" in summary_str
    assert "Total Parameters" in summary_str


def test_predict_and_predict_proba_apis():
    """
    11. Test: Verifies predict() and predict_proba() helper methods.
    """
    model = AegisQuantumAI()
    x = torch.randn(8, 40)

    preds = model.predict(x)
    probs = model.predict_proba(x)

    assert preds.shape == (8,)
    assert probs.shape == (8, 5)
    assert (preds >= 0).all() and (preds < 5).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(8), atol=1e-5)


def test_invalid_configuration_handling():
    """
    12. Test: Verifies invalid configuration options raise descriptive exceptions.
    """
    # Non-positive input_dim
    with pytest.raises(ValueError, match="must be a positive integer"):
        AegisModelConfig(input_dim=-10)

    # embedding_dim not divisible by transformer_heads
    with pytest.raises(ValueError, match="must be divisible by transformer_heads"):
        AegisModelConfig(embedding_dim=100, transformer_heads=8)

    # fusion_dim not divisible by attention_heads
    with pytest.raises(ValueError, match="must be divisible by attention_heads"):
        AegisModelConfig(fusion_dim=50, attention_heads=4)


def test_numerical_stability():
    """
    13. Test: Verifies model execution numerical stability with large inputs (no NaNs or Infs).
    """
    model = AegisQuantumAI()
    x = torch.randn(8, 40) * 100.0

    logits = model(x)

    assert not torch.isnan(logits).any(), "Logits contain NaN."
    assert not torch.isinf(logits).any(), "Logits contain Inf."


def test_autograd_gradient_backpropagation():
    """
    14. Test: Verifies autograd gradient backpropagation through all 8 stages.
    """
    model = AegisQuantumAI()
    x = torch.randn(4, 40, requires_grad=True)

    logits = model(x)
    loss = logits.sum()
    loss.backward()

    assert x.grad is not None and x.grad.shape == (4, 40), "Input x gradient missing."
    assert model.vqc.weights.grad is not None, "VQC weights gradient missing."
    assert model.feature_embedding.linear.weight.grad is not None, "Embedding weights gradient missing."


def test_deterministic_seeded_behavior():
    """
    15. Test: Verifies deterministic output when PyTorch is seeded.
    """
    torch.manual_seed(42)
    m1 = AegisQuantumAI(random_seed=42)
    torch.manual_seed(42)
    m2 = AegisQuantumAI(random_seed=42)

    m1.eval()
    m2.eval()

    x = torch.randn(4, 40)
    with torch.no_grad():
        out1 = m1(x)
        out2 = m2(x)

    assert torch.allclose(out1, out2, atol=1e-5)


def test_full_8stage_end_to_end_pipeline_integration():
    """
    16. Full End-to-End Aegis Quantum AI Pipeline Integration Test:

        Raw Input (16, 40)
            ↓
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

        Verifies complete end-to-end execution of the full Aegis Quantum AI hybrid architecture!
    """
    batch_size = 16
    input_dim = 40
    num_classes = 5

    model = AegisQuantumAI(input_dim=input_dim, num_classes=num_classes)
    raw_input = torch.randn(batch_size, input_dim)

    logits, probs, meta, intermediate = model(
        raw_input, return_intermediate=True, return_metadata=True
    )

    assert logits.shape == (batch_size, num_classes)
    assert probs.shape == (batch_size, num_classes)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(batch_size), atol=1e-5)

    assert "predicted_class" in meta
    assert "prediction_probability" in meta
    assert "confidence" in meta
    assert "total_pipeline_inference_time_ms" in meta

    assert intermediate["stage1_embedding"].shape == (batch_size, 128)
    assert intermediate["stage3_compression"].shape == (batch_size, 1, 64)
    assert intermediate["stage5_quantum_features"].shape == (batch_size, 1, 8)
    assert intermediate["stage6_fused_features"].shape == (batch_size, 1, 64)
    assert intermediate["stage7_refined_features"].shape == (batch_size, 1, 64)
