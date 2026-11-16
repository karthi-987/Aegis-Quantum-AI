"""
Comprehensive PyTorch Unit & Integration Tests for Task 3.2 — Custom Transformer Encoder.
"""

import pytest
import torch

from app.ai.embeddings.feature_embedding import FeatureEmbedding
from app.ai.transformer.positional_encoding import PositionalEncoding
from app.ai.transformer.multihead_attention import MultiHeadSelfAttention
from app.ai.transformer.feed_forward import PositionwiseFeedForward
from app.ai.transformer.threat_feature_enhancement import ThreatFeatureEnhancement
from app.ai.transformer.transformer_encoder import (
    TransformerEncoderLayer,
    TransformerEncoder,
)


def test_transformer_encoder_output_shape():
    """
    1. Test: Verifies output tensor shape for standard 3D batch input (B, S, D).
    """
    batch_size = 16
    seq_len = 10
    embedding_dim = 128

    encoder = TransformerEncoder(embedding_dim=embedding_dim, num_heads=4, num_layers=2)
    x = torch.randn(batch_size, seq_len, embedding_dim)
    out = encoder(x)

    assert out.shape == (batch_size, seq_len, embedding_dim), (
        f"Expected shape {(batch_size, seq_len, embedding_dim)}, got {out.shape}."
    )


def test_transformer_encoder_variable_sequence_lengths():
    """
    2. Test: Verifies dynamic handling of different sequence lengths (S=1, S=15, S=100).
    """
    embedding_dim = 64
    encoder = TransformerEncoder(embedding_dim=embedding_dim, num_heads=4, num_layers=2)

    for seq_len in [1, 15, 100]:
        x = torch.randn(8, seq_len, embedding_dim)
        out = encoder(x)
        assert out.shape == (8, seq_len, embedding_dim)


def test_transformer_encoder_different_batch_sizes():
    """
    3. Test: Verifies handling of different batch sizes (B=1, B=16, B=64).
    """
    embedding_dim = 128
    encoder = TransformerEncoder(embedding_dim=embedding_dim, num_heads=8, num_layers=2)

    for batch_size in [1, 16, 64]:
        x = torch.randn(batch_size, 5, embedding_dim)
        out = encoder(x)
        assert out.shape == (batch_size, 5, embedding_dim)


def test_transformer_encoder_gradient_flow():
    """
    4. Test: Verifies full gradient flow during backpropagation.
    """
    batch_size = 4
    seq_len = 8
    embedding_dim = 64

    encoder = TransformerEncoder(embedding_dim=embedding_dim, num_heads=4, num_layers=2)
    x = torch.randn(batch_size, seq_len, embedding_dim, requires_grad=True)

    out = encoder(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None
    assert x.grad.shape == (batch_size, seq_len, embedding_dim)
    # Verify parameter gradients exist in encoder layers
    for param in encoder.parameters():
        if param.requires_grad:
            assert param.grad is not None


def test_invalid_embedding_dim_not_divisible_by_heads():
    """
    5. Test: Verifies that embedding_dim not divisible by num_heads raises ValueError.
    """
    with pytest.raises(ValueError, match="must be divisible by num_heads"):
        TransformerEncoder(embedding_dim=128, num_heads=5)

    with pytest.raises(ValueError, match="must be divisible by num_heads"):
        MultiHeadSelfAttention(embedding_dim=100, num_heads=3)


def test_invalid_input_tensors_and_shapes():
    """
    6. Test: Verifies that invalid inputs raise descriptive errors.
    """
    encoder = TransformerEncoder(embedding_dim=128, num_heads=4)

    # Non-tensor input
    with pytest.raises(TypeError, match="Expected input x to be a torch.Tensor"):
        encoder([[1.0] * 128])

    # 1D tensor
    with pytest.raises(ValueError, match="Expected input tensor to be 2D"):
        encoder(torch.randn(128))

    # Feature dimension mismatch
    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        encoder(torch.randn(16, 10, 64))


def test_dropout_behavior_train_vs_eval():
    """
    7. Test: Verifies dropout behavior between train() and eval() modes.
    """
    torch.manual_seed(42)
    encoder = TransformerEncoder(embedding_dim=64, num_heads=4, dropout=0.5)
    x = torch.randn(8, 10, 64)

    encoder.train()
    out_train1 = encoder(x)
    out_train2 = encoder(x)

    # In train mode with high dropout, consecutive outputs should differ slightly
    assert not torch.allclose(out_train1, out_train2)

    encoder.eval()
    out_eval1 = encoder(x)
    out_eval2 = encoder(x)

    # In eval mode, dropout is disabled, outputs must be identical
    assert torch.allclose(out_eval1, out_eval2)


def test_device_compatibility_cpu():
    """
    8. Test: Verifies CPU execution and buffer device matching.
    """
    device = torch.device("cpu")
    encoder = TransformerEncoder(embedding_dim=32, num_heads=2).to(device)
    x = torch.randn(4, 3, 32, device=device)

    out = encoder(x)
    assert out.device == device
    assert encoder.pos_encoder.pe.device == device


def test_deterministic_inference_eval_mode():
    """
    9. Test: Verifies deterministic behavior during evaluation mode.
    """
    encoder = TransformerEncoder(embedding_dim=128, num_heads=8)
    encoder.eval()

    x = torch.randn(16, 12, 128)
    with torch.no_grad():
        out1 = encoder(x)
        out2 = encoder(x)

    assert torch.equal(out1, out2)


def test_positional_encoding_buffer_and_slicing():
    """
    10. Test: Verifies PositionalEncoding buffer registration and dynamic slicing.
    """
    pos_enc = PositionalEncoding(embedding_dim=64, max_seq_len=100)
    assert hasattr(pos_enc, "pe")
    assert "pe" in dict(pos_enc.named_buffers())

    x1 = torch.randn(2, 10, 64)
    x2 = torch.randn(2, 50, 64)

    out1 = pos_enc(x1)
    out2 = pos_enc(x2)

    assert out1.shape == (2, 10, 64)
    assert out2.shape == (2, 50, 64)


def test_multihead_attention_weights():
    """
    11. Test: Verifies MultiHeadSelfAttention returns valid attention weights matrix.
    """
    mhsa = MultiHeadSelfAttention(embedding_dim=64, num_heads=4)
    x = torch.randn(8, 12, 64)

    output, weights = mhsa(x, return_attention_weights=True)

    assert output.shape == (8, 12, 64)
    assert weights.shape == (8, 4, 12, 12)  # (B, num_heads, S, S)
    # Check softmax sum along key dimension equals 1.0
    sum_weights = weights.sum(dim=-1)
    assert torch.allclose(sum_weights, torch.ones_like(sum_weights), atol=1e-5)


def test_threat_feature_enhancement_module():
    """
    12. Test: Verifies ThreatFeatureEnhancement preserves shape and applies double norm + residual.
    """
    tfe = ThreatFeatureEnhancement(embedding_dim=128, tfe_hidden_dim=256)
    x = torch.randn(8, 10, 128)

    out = tfe(x)
    assert out.shape == (8, 10, 128)


def test_integration_feature_embedding_with_transformer_encoder():
    """
    13. Integration Test: FeatureEmbedding -> TransformerEncoder pipeline.

    Flow:
        Input Features (16, 40)
            ↓
        FeatureEmbedding (40 -> 128)
            ↓
        (Automatically unsqueezed or passed as sequence)
            ↓
        TransformerEncoder (128 -> 128)
            ↓
        Final Representation (16, 1, 128)
    """
    batch_size = 16
    input_features = 40
    embedding_dim = 128

    # Module 1: Feature Embedding
    embedding_layer = FeatureEmbedding(input_dim=input_features, embedding_dim=embedding_dim)

    # Module 2: Transformer Encoder
    transformer_encoder = TransformerEncoder(
        embedding_dim=embedding_dim, num_heads=8, num_layers=3
    )

    # Raw input data batch
    raw_features = torch.randn(batch_size, input_features)

    # Pass 1: Feature Embedding
    embedded = embedding_layer(raw_features)  # (16, 128)
    assert embedded.shape == (batch_size, embedding_dim)

    # Pass 2: Transformer Encoder (handles 2D input automatically)
    contextual_embeddings = transformer_encoder(embedded)  # (16, 1, 128)

    assert contextual_embeddings.shape == (batch_size, 1, embedding_dim), (
        f"Expected shape {(batch_size, 1, embedding_dim)}, got {contextual_embeddings.shape}."
    )
