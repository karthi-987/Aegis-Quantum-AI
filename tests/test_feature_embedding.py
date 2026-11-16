"""
Unit tests for FeatureEmbedding PyTorch Module (Task 3.1).
"""

import pytest
import torch
from app.ai.embeddings.feature_embedding import FeatureEmbedding


def test_feature_embedding_basic_shape():
    """
    Verifies that an input tensor of shape (32, input_dim) outputs shape (32, 128).
    """
    batch_size = 32
    input_dim = 20
    embedding_dim = 128

    model = FeatureEmbedding(input_dim=input_dim, embedding_dim=embedding_dim)
    x = torch.randn(batch_size, input_dim)
    out = model(x)

    assert out.shape == (batch_size, embedding_dim), (
        f"Expected output shape {(batch_size, embedding_dim)}, but got {out.shape}."
    )


def test_feature_embedding_custom_dim_and_dropout():
    """
    Verifies custom embedding_dim (e.g., 256) and dropout rates.
    """
    batch_size = 16
    input_dim = 50
    embedding_dim = 256
    dropout = 0.2

    model = FeatureEmbedding(
        input_dim=input_dim, embedding_dim=embedding_dim, dropout=dropout
    )
    x = torch.randn(batch_size, input_dim)
    out = model(x)

    assert out.shape == (batch_size, embedding_dim)
    assert model.dropout_rate == 0.2


def test_feature_embedding_multidimensional_batch():
    """
    Verifies dynamic shape support for higher-dimensional batches (e.g. sequence length).
    Input: (16, 10, 30) -> Output: (16, 10, 64)
    """
    input_dim = 30
    embedding_dim = 64

    model = FeatureEmbedding(input_dim=input_dim, embedding_dim=embedding_dim)
    x = torch.randn(16, 10, input_dim)
    out = model(x)

    assert out.shape == (16, 10, embedding_dim)


def test_feature_embedding_invalid_init_parameters():
    """
    Verifies that invalid constructor parameters raise descriptive errors.
    """
    # Invalid input_dim
    with pytest.raises(ValueError, match="input_dim must be a positive integer"):
        FeatureEmbedding(input_dim=0)

    with pytest.raises(ValueError, match="input_dim must be a positive integer"):
        FeatureEmbedding(input_dim=-10)

    # Invalid embedding_dim
    with pytest.raises(ValueError, match="embedding_dim must be a positive integer"):
        FeatureEmbedding(input_dim=10, embedding_dim=0)

    # Invalid dropout
    with pytest.raises(ValueError, match="dropout rate must be a float between 0.0 and 1.0"):
        FeatureEmbedding(input_dim=10, dropout=1.5)

    with pytest.raises(ValueError, match="dropout rate must be a float between 0.0 and 1.0"):
        FeatureEmbedding(input_dim=10, dropout=-0.1)


def test_feature_embedding_invalid_forward_inputs():
    """
    Verifies that invalid forward inputs raise descriptive errors.
    """
    model = FeatureEmbedding(input_dim=20, embedding_dim=128)

    # Non-tensor input
    with pytest.raises(TypeError, match="Expected input to be a torch.Tensor"):
        model([[1.0] * 20])

    # 1D tensor input (less than 2D)
    with pytest.raises(ValueError, match="Expected input tensor to have at least 2 dimensions"):
        model(torch.randn(20))

    # Feature dimension mismatch
    with pytest.raises(ValueError, match="Input tensor trailing dimension mismatch"):
        model(torch.randn(32, 15))


def test_feature_embedding_gradient_flow():
    """
    Verifies gradient flow during backpropagation.
    """
    model = FeatureEmbedding(input_dim=10, embedding_dim=32)
    x = torch.randn(8, 10, requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None
    assert x.grad.shape == (8, 10)
    assert model.linear.weight.grad is not None
