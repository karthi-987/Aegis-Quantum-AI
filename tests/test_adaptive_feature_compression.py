"""
Comprehensive PyTorch Unit & Integration Tests for Task 3.3 — Adaptive Feature Compression (AFC).
"""

import pytest
import torch

from app.ai.embeddings.feature_embedding import FeatureEmbedding
from app.ai.transformer.transformer_encoder import TransformerEncoder
from app.ai.compression.feature_attention import FeatureAttention
from app.ai.compression.compression_utils import CompressionConfidenceEstimator
from app.ai.compression.adaptive_feature_compression import AdaptiveFeatureCompression


def test_afc_output_shape_default():
    """
    1. Test: Verifies output tensor shape for default compression (128 -> 64).
    """
    batch_size = 16
    seq_len = 10
    input_dim = 128
    compressed_dim = 64

    afc = AdaptiveFeatureCompression(input_dim=input_dim, compressed_dim=compressed_dim)
    x = torch.randn(batch_size, seq_len, input_dim)

    out = afc(x)
    assert out.shape == (batch_size, seq_len, compressed_dim), (
        f"Expected shape {(batch_size, seq_len, compressed_dim)}, got {out.shape}."
    )


def test_afc_custom_compression_dimensions():
    """
    2. Test: Verifies dynamic custom output dimensions (e.g. 256 -> 32, 128 -> 8).
    """
    afc1 = AdaptiveFeatureCompression(input_dim=256, compressed_dim=32)
    x1 = torch.randn(8, 5, 256)
    out1 = afc1(x1)
    assert out1.shape == (8, 5, 32)

    afc2 = AdaptiveFeatureCompression(input_dim=128, compressed_dim=8)
    x2 = torch.randn(4, 1, 128)
    out2 = afc2(x2)
    assert out2.shape == (4, 1, 8)


def test_feature_attention_values_and_shape():
    """
    3. Test: Verifies FeatureAttention returns attention weights bounded in [0, 1].
    """
    attn_layer = FeatureAttention(embedding_dim=64)
    x = torch.randn(8, 12, 64)

    weighted, weights = attn_layer(x)

    assert weighted.shape == (8, 12, 64)
    assert weights.shape == (8, 12, 64)
    # Check all attention values strictly in [0, 1]
    assert (weights >= 0.0).all() and (weights <= 1.0).all(), (
        "Attention weights must be bounded in [0, 1]."
    )


def test_compression_confidence_score_range():
    """
    4. Test: Verifies confidence score is in range [0.0, 1.0].
    """
    afc = AdaptiveFeatureCompression(
        input_dim=128, compressed_dim=64, return_confidence=True
    )
    x = torch.randn(16, 5, 128)

    out, confidence = afc(x)

    assert out.shape == (16, 5, 64)
    assert confidence.shape == (16, 1)
    assert (confidence >= 0.0).all() and (confidence <= 1.0).all(), (
        "Confidence score must be bounded in [0.0, 1.0]."
    )


def test_afc_residual_mode_toggle():
    """
    5. Test: Verifies behavior with use_residual=True vs use_residual=False.
    """
    x = torch.randn(4, 5, 128)

    afc_res = AdaptiveFeatureCompression(input_dim=128, compressed_dim=64, use_residual=True)
    afc_no_res = AdaptiveFeatureCompression(input_dim=128, compressed_dim=64, use_residual=False)

    out_res = afc_res(x)
    out_no_res = afc_no_res(x)

    assert out_res.shape == (4, 5, 64)
    assert out_no_res.shape == (4, 5, 64)
    assert hasattr(afc_res, "residual_proj")
    assert not hasattr(afc_no_res, "residual_proj")


def test_afc_different_batch_sizes():
    """
    6. Test: Verifies handling of different batch sizes (B=1, B=16, B=64).
    """
    afc = AdaptiveFeatureCompression(input_dim=128, compressed_dim=64)

    for batch_size in [1, 16, 64]:
        x = torch.randn(batch_size, 4, 128)
        out = afc(x)
        assert out.shape == (batch_size, 4, 64)


def test_afc_variable_sequence_lengths():
    """
    7. Test: Verifies handling of different sequence lengths (S=1, S=10, S=50).
    """
    afc = AdaptiveFeatureCompression(input_dim=128, compressed_dim=64)

    for seq_len in [1, 10, 50]:
        x = torch.randn(8, seq_len, 128)
        out = afc(x)
        assert out.shape == (8, seq_len, 64)


def test_afc_gradient_flow():
    """
    8. Test: Verifies gradient flow through all sub-modules during backpropagation.
    """
    batch_size = 4
    seq_len = 5
    input_dim = 128
    compressed_dim = 64

    afc = AdaptiveFeatureCompression(input_dim=input_dim, compressed_dim=compressed_dim)
    x = torch.randn(batch_size, seq_len, input_dim, requires_grad=True)

    out, attn, conf = afc(x, return_attention=True, return_confidence=True)
    loss = out.sum() + conf.sum()
    loss.backward()

    assert x.grad is not None
    assert x.grad.shape == (batch_size, seq_len, input_dim)
    for name, param in afc.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient missing for parameter {name}"


def test_afc_invalid_constructor_parameters():
    """
    9. Test: Verifies invalid constructor parameters raise descriptive exceptions.
    """
    # compressed_dim >= input_dim
    with pytest.raises(ValueError, match="must be strictly less than input_dim"):
        AdaptiveFeatureCompression(input_dim=64, compressed_dim=64)

    with pytest.raises(ValueError, match="must be strictly less than input_dim"):
        AdaptiveFeatureCompression(input_dim=64, compressed_dim=128)

    # Non-positive input_dim
    with pytest.raises(ValueError, match="must be a positive integer"):
        AdaptiveFeatureCompression(input_dim=0, compressed_dim=64)

    # Non-positive compressed_dim
    with pytest.raises(ValueError, match="must be a positive integer"):
        AdaptiveFeatureCompression(input_dim=128, compressed_dim=-5)

    # Invalid dropout
    with pytest.raises(ValueError, match="dropout must be a float between 0.0 and 1.0"):
        AdaptiveFeatureCompression(input_dim=128, compressed_dim=64, dropout=1.5)


def test_afc_invalid_forward_inputs():
    """
    10. Test: Verifies invalid forward inputs raise descriptive exceptions.
    """
    afc = AdaptiveFeatureCompression(input_dim=128, compressed_dim=64)

    # Non-tensor input
    with pytest.raises(TypeError, match="Expected input x to be a torch.Tensor"):
        afc([[1.0] * 128])

    # 1D tensor input
    with pytest.raises(ValueError, match="Expected input tensor to be 2D"):
        afc(torch.randn(128))

    # Feature dimension mismatch
    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        afc(torch.randn(8, 5, 64))


def test_afc_eval_mode_deterministic():
    """
    11. Test: Verifies evaluation mode yields deterministic inference outputs.
    """
    afc = AdaptiveFeatureCompression(input_dim=128, compressed_dim=64, dropout=0.3)
    afc.eval()

    x = torch.randn(8, 5, 128)
    with torch.no_grad():
        out1 = afc(x)
        out2 = afc(x)

    assert torch.equal(out1, out2)


def test_full_pipeline_integration_embedding_transformer_afc():
    """
    12. Full Integration Test:
        FeatureEmbedding (40 -> 128)
            ↓
        TransformerEncoder (128 -> 128)
            ↓
        AdaptiveFeatureCompression (128 -> 64)
            ↓
        Final Output: (16, 1, 64)
    """
    batch_size = 16
    raw_input_dim = 40
    embedding_dim = 128
    compressed_dim = 64

    # 1. Feature Embedding Layer
    embedding_layer = FeatureEmbedding(input_dim=raw_input_dim, embedding_dim=embedding_dim)

    # 2. Custom Transformer Encoder
    transformer_encoder = TransformerEncoder(
        embedding_dim=embedding_dim, num_heads=8, num_layers=2
    )

    # 3. Adaptive Feature Compression (AFC)
    afc = AdaptiveFeatureCompression(
        input_dim=embedding_dim, compressed_dim=compressed_dim, use_residual=True
    )

    # Raw input data
    raw_features = torch.randn(batch_size, raw_input_dim)

    # Execution flow
    embedded = embedding_layer(raw_features)                     # (16, 128)
    encoded = transformer_encoder(embedded)                     # (16, 1, 128)
    compressed, attn_map, conf = afc(
        encoded, return_attention=True, return_confidence=True
    )                                                           # (16, 1, 64)

    assert embedded.shape == (batch_size, embedding_dim)
    assert encoded.shape == (batch_size, 1, embedding_dim)
    assert compressed.shape == (batch_size, 1, compressed_dim), (
        f"Expected final compressed shape {(batch_size, 1, compressed_dim)}, got {compressed.shape}."
    )
    assert attn_map.shape == (batch_size, 1, embedding_dim)
    assert conf.shape == (batch_size, 1)
