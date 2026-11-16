"""
Comprehensive PyTorch Unit & Integration Tests for Task 3.4 — Quantum Feature Encoder (QFE).
"""

import math
import pytest
import torch

from app.ai.embeddings.feature_embedding import FeatureEmbedding
from app.ai.transformer.transformer_encoder import TransformerEncoder
from app.ai.compression.adaptive_feature_compression import AdaptiveFeatureCompression
from app.ai.quantum.encoding_utils import FeatureNormalizer, QubitMapper
from app.ai.quantum.encoding_strategies import AngleEncodingStrategy, get_encoding_strategy
from app.ai.quantum.quantum_feature_encoder import QuantumFeatureEncoder


def test_qfe_output_tensor_shapes_default():
    """
    1. Test: Verifies output tensor shapes for default QFE (64 features -> 8 qubits).
    Output parameter shapes should be (batch_size, seq_len, num_qubits).
    """
    batch_size = 16
    seq_len = 5
    input_dim = 64
    num_qubits = 8

    qfe = QuantumFeatureEncoder(input_dim=input_dim, num_qubits=num_qubits)
    x = torch.randn(batch_size, seq_len, input_dim)

    params, meta = qfe(x)

    assert "rx" in params and "ry" in params and "rz" in params
    assert params["rx"].shape == (batch_size, seq_len, num_qubits)
    assert params["ry"].shape == (batch_size, seq_len, num_qubits)
    assert params["rz"].shape == (batch_size, seq_len, num_qubits)


def test_qfe_parameter_ranges_pi_mode():
    """
    2. Test: Verifies parameter values in 'pi' mode are strictly bounded in [-π, π].
    """
    qfe = QuantumFeatureEncoder(input_dim=32, num_qubits=8, normalization_mode="pi")
    x = torch.randn(10, 3, 32) * 50.0  # Large values to test bounds

    params, _ = qfe(x)
    rx = params["rx"]

    pi = math.pi
    assert (rx >= -pi - 1e-5).all() and (rx <= pi + 1e-5).all(), (
        f"Rx values in 'pi' mode must be bounded in [-π, π], got min={rx.min()}, max={rx.max()}."
    )


def test_qfe_parameter_ranges_two_pi_mode():
    """
    3. Test: Verifies parameter values in 'two_pi' mode are strictly bounded in [0, 2π].
    """
    qfe = QuantumFeatureEncoder(input_dim=32, num_qubits=8, normalization_mode="two_pi")
    x = torch.randn(10, 3, 32) * 50.0

    params, _ = qfe(x)
    rx = params["rx"]

    two_pi = 2.0 * math.pi
    assert (rx >= -1e-5).all() and (rx <= two_pi + 1e-5).all(), (
        f"Rx values in 'two_pi' mode must be bounded in [0, 2π], got min={rx.min()}, max={rx.max()}."
    )


def test_qubit_mapping_grouping():
    """
    4. Test: Verifies QubitMapper 'grouping' strategy correctly projects input_dim -> num_qubits.
    """
    mapper = QubitMapper(input_dim=64, num_qubits=8, strategy="grouping")
    x = torch.randn(4, 2, 64)

    out = mapper(x)
    assert out.shape == (4, 2, 8)


def test_qubit_mapping_padding_behaviour():
    """
    5. Test: Verifies QubitMapper 'one_to_one' strategy pads zeros when input_dim < num_qubits.
    """
    mapper = QubitMapper(input_dim=4, num_qubits=8, strategy="one_to_one")
    x = torch.randn(2, 3, 4)

    out = mapper(x)
    assert out.shape == (2, 3, 8)
    # Check that padded elements (last 4 channels) are all 0.0
    assert (out[:, :, 4:] == 0.0).all()


def test_qubit_mapping_truncation_behaviour():
    """
    6. Test: Verifies QubitMapper 'one_to_one' truncates features when input_dim > num_qubits.
    """
    mapper = QubitMapper(input_dim=16, num_qubits=8, strategy="one_to_one")
    x = torch.randn(2, 3, 16)

    out = mapper(x)
    assert out.shape == (2, 3, 8)
    assert torch.equal(out, x[:, :, :8])


def test_qfe_metadata_generation():
    """
    7. Test: Verifies complete metadata dictionary generation with all expected fields.
    """
    qfe = QuantumFeatureEncoder(input_dim=64, num_qubits=8, encoding_method="angle")
    x = torch.randn(4, 2, 64)

    _, meta = qfe(x)

    required_keys = [
        "encoding_method",
        "normalization_mode",
        "number_of_features",
        "number_of_qubits",
        "compression_ratio",
        "estimated_circuit_depth",
        "encoding_timestamp",
    ]
    for key in required_keys:
        assert key in meta, f"Metadata missing required key '{key}'."

    assert meta["encoding_method"] == "angle"
    assert meta["number_of_features"] == 64
    assert meta["number_of_qubits"] == 8
    assert meta["compression_ratio"] == 8.0
    assert meta["estimated_circuit_depth"] == 3


def test_qfe_different_batch_sizes():
    """
    8. Test: Verifies QFE handles different batch sizes (B=1, B=16, B=64).
    """
    qfe = QuantumFeatureEncoder(input_dim=32, num_qubits=4)

    for batch_size in [1, 16, 64]:
        x = torch.randn(batch_size, 3, 32)
        params, _ = qfe(x)
        assert params["rx"].shape == (batch_size, 3, 4)


def test_qfe_variable_input_dimensions():
    """
    9. Test: Verifies QFE handles different input dimensions (16, 64, 128).
    """
    for dim in [16, 64, 128]:
        qfe = QuantumFeatureEncoder(input_dim=dim, num_qubits=8)
        x = torch.randn(4, 2, dim)
        params, meta = qfe(x)
        assert params["rx"].shape == (4, 2, 8)
        assert meta["number_of_features"] == dim


def test_qfe_invalid_parameters():
    """
    10. Test: Verifies invalid constructor and forward parameters raise descriptive exceptions.
    """
    # Non-positive input_dim
    with pytest.raises(ValueError, match="input_dim must be a positive integer"):
        QuantumFeatureEncoder(input_dim=0, num_qubits=8)

    # Non-positive num_qubits
    with pytest.raises(ValueError, match="num_qubits must be a positive integer"):
        QuantumFeatureEncoder(input_dim=64, num_qubits=-2)

    # Unsupported encoding method
    with pytest.raises(ValueError, match="Unsupported encoding_method"):
        QuantumFeatureEncoder(input_dim=64, encoding_method="invalid_method")

    # Invalid normalization mode
    with pytest.raises(ValueError, match="Invalid normalization_mode"):
        QuantumFeatureEncoder(input_dim=64, normalization_mode="invalid_mode")


def test_qfe_gradient_compatibility():
    """
    11. Test: Verifies PyTorch autograd gradient flow through normalizer & qubit mapper.
    """
    qfe = QuantumFeatureEncoder(input_dim=32, num_qubits=8)
    x = torch.randn(4, 2, 32, requires_grad=True)

    params, _ = qfe(x)
    loss = params["rx"].sum() + params["ry"].sum()
    loss.backward()

    assert x.grad is not None
    assert x.grad.shape == (4, 2, 32)


def test_full_4stage_pipeline_integration():
    """
    12. Full 4-Stage Architecture Integration Test:

        Stage 1: FeatureEmbedding (40 -> 128)
            ↓
        Stage 2: TransformerEncoder (128 -> 128)
            ↓
        Stage 3: AdaptiveFeatureCompression (128 -> 64)
            ↓
        Stage 4: QuantumFeatureEncoder (64 -> 8 qubits)

        Verifies complete end-to-end execution from raw tabular features
        to quantum circuit parameter tensors.
    """
    batch_size = 16
    raw_features = 40
    embed_dim = 128
    compressed_dim = 64
    qubits = 8

    # Instantiate all 4 pipeline stages
    l1_embed = FeatureEmbedding(input_dim=raw_features, embedding_dim=embed_dim)
    l2_trans = TransformerEncoder(embedding_dim=embed_dim, num_heads=8, num_layers=2)
    l3_afc = AdaptiveFeatureCompression(input_dim=embed_dim, compressed_dim=compressed_dim)
    l4_qfe = QuantumFeatureEncoder(input_dim=compressed_dim, num_qubits=qubits, encoding_method="angle")

    # Raw input data
    raw_input = torch.randn(batch_size, raw_features)

    # Execution flow
    x1 = l1_embed(raw_input)                     # (16, 128)
    x2 = l2_trans(x1)                           # (16, 1, 128)
    x3 = l3_afc(x2)                             # (16, 1, 64)
    q_params, meta = l4_qfe(x3)                 # (16, 1, 8)

    assert x1.shape == (batch_size, embed_dim)
    assert x2.shape == (batch_size, 1, embed_dim)
    assert x3.shape == (batch_size, 1, compressed_dim)
    assert q_params["rx"].shape == (batch_size, 1, qubits)
    assert q_params["ry"].shape == (batch_size, 1, qubits)
    assert q_params["rz"].shape == (batch_size, 1, qubits)

    assert meta["number_of_features"] == 64
    assert meta["number_of_qubits"] == 8
    assert meta["encoding_method"] == "angle"
