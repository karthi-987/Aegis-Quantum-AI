"""
Comprehensive PyTorch & PennyLane Unit & Integration Tests for Task 3.5 — Variational Quantum Circuit (VQC).
"""

import pytest
import torch

from app.ai.embeddings.feature_embedding import FeatureEmbedding
from app.ai.transformer.transformer_encoder import TransformerEncoder
from app.ai.compression.adaptive_feature_compression import AdaptiveFeatureCompression
from app.ai.quantum.quantum_feature_encoder import QuantumFeatureEncoder
from app.ai.quantum.quantum_device import QuantumDeviceManager
from app.ai.quantum.variational_quantum_circuit import VariationalQuantumCircuit


def test_vqc_output_shape_2d_and_3d():
    """
    1. Test: Verifies VQC output shape for 2D (B, Q) and 3D (B, S, Q) parameter inputs.
    """
    num_qubits = 8
    vqc = VariationalQuantumCircuit(num_qubits=num_qubits, num_layers=2)

    # 2D Input: (batch_size=4, num_qubits=8)
    params_2d = {"rx": torch.randn(4, num_qubits)}
    out_2d, meta_2d = vqc(params_2d)

    assert out_2d.shape == (4, num_qubits), f"Expected shape (4, {num_qubits}), got {out_2d.shape}."

    # 3D Input: (batch_size=4, seq_len=3, num_qubits=8)
    params_3d = {"rx": torch.randn(4, 3, num_qubits)}
    out_3d, meta_3d = vqc(params_3d)

    assert out_3d.shape == (4, 3, num_qubits), f"Expected shape (4, 3, {num_qubits}), got {out_3d.shape}."


def test_vqc_gradient_propagation():
    """
    2. Test: Verifies PyTorch autograd gradient flow through VQC weights.
    """
    vqc = VariationalQuantumCircuit(num_qubits=4, num_layers=1)
    params = {"rx": torch.randn(2, 4, requires_grad=True)}

    out, _ = vqc(params)
    loss = out.sum()
    loss.backward()

    assert vqc.weights.grad is not None, "VQC weights gradient missing."
    assert vqc.weights.grad.shape == (1, 4, 3)
    assert params["rx"].grad is not None, "Input params gradient missing."


def test_vqc_batch_execution_sizes():
    """
    3. Test: Verifies VQC batch execution for B=1, B=8, B=16.
    """
    vqc = VariationalQuantumCircuit(num_qubits=4, num_layers=1)

    for batch_size in [1, 8, 16]:
        params = {"rx": torch.randn(batch_size, 4)}
        out, _ = vqc(params)
        assert out.shape == (batch_size, 4)


def test_vqc_different_qubit_counts():
    """
    4. Test: Verifies VQC execution for different qubit counts (4, 8).
    """
    for n_q in [4, 8]:
        vqc = VariationalQuantumCircuit(num_qubits=n_q, num_layers=1)
        params = {"rx": torch.randn(2, n_q)}
        out, meta = vqc(params)
        assert out.shape == (2, n_q)
        assert meta["number_of_qubits"] == n_q


def test_vqc_different_layer_counts():
    """
    5. Test: Verifies VQC execution for different layer counts (L=1, L=2, L=3).
    """
    for n_l in [1, 2, 3]:
        vqc = VariationalQuantumCircuit(num_qubits=4, num_layers=n_l)
        params = {"rx": torch.randn(2, 4)}
        out, meta = vqc(params)
        assert out.shape == (2, 4)
        assert meta["number_of_layers"] == n_l
        assert meta["trainable_parameter_count"] == n_l * 4 * 3


def test_quantum_device_manager_initialization():
    """
    6. Test: Verifies device manager instantiates default.qubit and lightning.qubit.
    """
    dm_default = QuantumDeviceManager(device_name="default.qubit", num_qubits=4)
    dev_default = dm_default.create_device()
    assert dev_default is not None

    dm_lightning = QuantumDeviceManager(device_name="lightning.qubit", num_qubits=4)
    dev_lightning = dm_lightning.create_device()
    assert dev_lightning is not None


def test_vqc_metadata_generation():
    """
    7. Test: Verifies VQC returns complete execution metadata dict.
    """
    vqc = VariationalQuantumCircuit(num_qubits=6, num_layers=2, device_name="default.qubit")
    params = {"rx": torch.randn(2, 6)}

    _, meta = vqc(params)

    required_keys = [
        "device_name",
        "number_of_qubits",
        "number_of_layers",
        "shots",
        "circuit_depth",
        "measurement_type",
        "entanglement_strategy",
        "execution_time_ms",
        "trainable_parameter_count",
    ]
    for key in required_keys:
        assert key in meta, f"Metadata missing required key '{key}'."

    assert meta["device_name"] == "default.qubit"
    assert meta["number_of_qubits"] == 6
    assert meta["number_of_layers"] == 2
    assert meta["trainable_parameter_count"] == 2 * 6 * 3
    assert meta["execution_time_ms"] >= 0.0


def test_vqc_invalid_parameters():
    """
    8. Test: Verifies invalid constructor and forward parameters raise descriptive exceptions.
    """
    # Non-positive qubits
    with pytest.raises(ValueError, match="num_qubits must be a positive integer"):
        VariationalQuantumCircuit(num_qubits=0)

    # Non-positive layers
    with pytest.raises(ValueError, match="num_layers must be a positive integer"):
        VariationalQuantumCircuit(num_layers=-1)

    # Unsupported device name
    with pytest.raises(ValueError, match="Unsupported device_name"):
        VariationalQuantumCircuit(device_name="invalid_device")

    # Invalid input format
    vqc = VariationalQuantumCircuit(num_qubits=4)
    with pytest.raises(TypeError, match="Expected params to be a dict or torch.Tensor"):
        vqc([1.0, 2.0, 3.0, 4.0])


def test_vqc_cpu_execution():
    """
    9. Test: Verifies CPU execution and tensor placement.
    """
    device = torch.device("cpu")
    vqc = VariationalQuantumCircuit(num_qubits=4, num_layers=1).to(device)
    params = {"rx": torch.randn(2, 4, device=device)}

    out, _ = vqc(params)
    assert out.device == device


def test_vqc_forward_numerical_stability():
    """
    10. Test: Verifies output expectation values are bounded in [-1.0, 1.0] with no NaNs/Infs.
    """
    vqc = VariationalQuantumCircuit(num_qubits=4, num_layers=2)
    params = {"rx": torch.randn(8, 4) * 10.0}

    out, _ = vqc(params)

    assert not torch.isnan(out).any(), "Output contains NaN."
    assert not torch.isinf(out).any(), "Output contains Inf."
    assert (out >= -1.0 - 1e-4).all() and (out <= 1.0 + 1e-4).all(), (
        f"PauliZ expectation values must be bounded in [-1, 1], got min={out.min()}, max={out.max()}."
    )


def test_vqc_deterministic_seeded_behavior():
    """
    11. Test: Verifies deterministic output when PyTorch and device are seeded.
    """
    torch.manual_seed(42)
    vqc1 = VariationalQuantumCircuit(num_qubits=4, num_layers=2, seed=42)
    torch.manual_seed(42)
    vqc2 = VariationalQuantumCircuit(num_qubits=4, num_layers=2, seed=42)

    vqc1.eval()
    vqc2.eval()

    params = {"rx": torch.randn(2, 4)}

    out1, _ = vqc1(params)
    out2, _ = vqc2(params)

    assert torch.allclose(out1, out2, atol=1e-5)


def test_integration_qfe_with_vqc():
    """
    12. Integration Test: QFE -> VQC pipeline.
    """
    input_dim = 64
    num_qubits = 8

    qfe = QuantumFeatureEncoder(input_dim=input_dim, num_qubits=num_qubits)
    vqc = VariationalQuantumCircuit(num_qubits=num_qubits, num_layers=2)

    x = torch.randn(4, 2, input_dim)

    # Pass 1: QFE
    q_params, qfe_meta = qfe(x)

    # Pass 2: VQC
    q_features, vqc_meta = vqc(q_params)

    assert q_features.shape == (4, 2, num_qubits)
    assert qfe_meta["number_of_qubits"] == num_qubits
    assert vqc_meta["number_of_qubits"] == num_qubits


def test_full_5stage_end_to_end_architecture():
    """
    13. Full 5-Stage Architecture Integration Test:

        Stage 1: FeatureEmbedding (40 -> 128)
            ↓
        Stage 2: TransformerEncoder (128 -> 128)
            ↓
        Stage 3: AdaptiveFeatureCompression (128 -> 64)
            ↓
        Stage 4: QuantumFeatureEncoder (64 -> 8 qubits)
            ↓
        Stage 5: VariationalQuantumCircuit (8 qubits -> 8 quantum features)

        Verifies complete end-to-end quantum-classical execution!
    """
    batch_size = 16
    raw_features = 40
    embed_dim = 128
    compressed_dim = 64
    qubits = 8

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

    # Raw input data batch
    raw_input = torch.randn(batch_size, raw_features)

    # Full 5-Stage Execution
    e1 = l1_embed(raw_input)                     # (16, 128)
    e2 = l2_trans(e1)                           # (16, 1, 128)
    e3 = l3_afc(e2)                             # (16, 1, 64)
    q_params, qfe_meta = l4_qfe(e3)             # Rx, Ry, Rz: (16, 1, 8)
    q_features, vqc_meta = l5_vqc(q_params)     # (16, 1, 8)

    assert e1.shape == (batch_size, embed_dim)
    assert e2.shape == (batch_size, 1, embed_dim)
    assert e3.shape == (batch_size, 1, compressed_dim)
    assert q_features.shape == (batch_size, 1, qubits)

    assert qfe_meta["number_of_qubits"] == qubits
    assert vqc_meta["number_of_qubits"] == qubits
    assert vqc_meta["trainable_parameter_count"] == 2 * qubits * 3
