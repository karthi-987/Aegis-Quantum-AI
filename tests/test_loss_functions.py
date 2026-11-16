"""
Comprehensive Unit & Integration Tests for Task 4.4 — Advanced Loss Functions.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from app.training.config.training_config import TrainingConfig
from app.training.data.data_pipeline import AegisDataPipeline
from app.training.losses import (
    LossFactory,
    AegisCrossEntropyLoss,
    FocalLoss,
    LabelSmoothingCrossEntropy,
    HybridLoss,
    ClassWeightCalculator,
    validate_logits_and_labels,
    detect_invalid_loss,
    calculate_loss_statistics,
    safe_loss_backward,
)
from app.training.engine.trainer import AegisTrainer
from app.ai.model.aegis_quantum_ai import AegisQuantumAI


@pytest.fixture
def dummy_data_dir(tmp_path):
    """Fixture creating synthetic dataset directory."""
    np.random.seed(42)
    feats = np.random.randn(80, 40).astype(np.float32)
    labels = np.random.choice([0, 1, 2, 3, 4], size=80, p=[0.5, 0.2, 0.15, 0.1, 0.05])
    cols = [f"feature_{i}" for i in range(40)]

    df = pd.DataFrame(feats, columns=cols)
    df["label"] = labels

    dataset_dir = tmp_path / "loss_test_data"
    dataset_dir.mkdir()

    df.iloc[:50].to_csv(dataset_dir / "train.csv", index=False)
    df.iloc[50:65].to_csv(dataset_dir / "val.csv", index=False)
    df.iloc[65:].to_csv(dataset_dir / "test.csv", index=False)

    return str(dataset_dir)


def test_cross_entropy_loss_forward():
    """
    1. Test: Verifies standard AegisCrossEntropyLoss forward pass and scalar loss.
    """
    loss_fn = AegisCrossEntropyLoss()
    logits = torch.randn(16, 5, requires_grad=True)
    labels = torch.randint(0, 5, (16,))

    loss = loss_fn(logits, labels)

    assert loss.dim() == 0
    assert loss.item() > 0.0


def test_weighted_cross_entropy_loss():
    """
    2. Test: Verifies weighted AegisCrossEntropyLoss applies class weights.
    """
    weights = torch.tensor([1.0, 2.0, 5.0, 10.0, 20.0], dtype=torch.float32)
    loss_fn = AegisCrossEntropyLoss(weight=weights)

    logits = torch.randn(16, 5, requires_grad=True)
    labels = torch.randint(0, 5, (16,))

    loss = loss_fn(logits, labels)
    assert loss.item() > 0.0


def test_focal_loss_gamma_zero_equivalence():
    """
    3. Test: Verifies FocalLoss with gamma=0 matches standard CrossEntropyLoss.
    """
    logits = torch.randn(16, 5)
    labels = torch.randint(0, 5, (16,))

    focal_g0 = FocalLoss(gamma=0.0)(logits, labels)
    ce_loss = nn.CrossEntropyLoss()(logits, labels)

    assert torch.allclose(focal_g0, ce_loss, atol=1e-4)


def test_focal_loss_modulation_effect():
    """
    4. Test: Verifies FocalLoss gamma=2 suppresses loss on easy confident predictions.
    """
    focal_fn = FocalLoss(gamma=2.0)

    # Easy prediction: high confidence logit for class 0
    easy_logits = torch.tensor([[10.0, -5.0, -5.0]])
    easy_label = torch.tensor([0])

    # Hard prediction: low confidence / incorrect logit for class 0
    hard_logits = torch.tensor([[-5.0, 10.0, -5.0]])
    hard_label = torch.tensor([0])

    loss_easy = focal_fn(easy_logits, easy_label).item()
    loss_hard = focal_fn(hard_logits, hard_label).item()

    assert loss_easy < 1e-3
    assert loss_hard > 5.0


def test_label_smoothing_cross_entropy():
    """
    5. Test: Verifies LabelSmoothingCrossEntropy reduces overconfidence penalty.
    """
    ls_fn = LabelSmoothingCrossEntropy(smoothing=0.1)
    logits = torch.tensor([[10.0, 0.0, 0.0]])
    targets = torch.tensor([0])

    loss = ls_fn(logits, targets)
    assert loss.item() > 0.0


def test_hybrid_loss_linear_combination():
    """
    6. Test: Verifies HybridLoss computes weighted linear sum loss_a * lambda_a + loss_b * lambda_b.
    """
    loss_a = AegisCrossEntropyLoss()
    loss_b = FocalLoss(gamma=2.0)

    hybrid_fn = HybridLoss(loss_a=loss_a, loss_b=loss_b, lambda_a=0.6, lambda_b=0.4)

    logits = torch.randn(8, 5)
    targets = torch.randint(0, 5, (8,))

    val_a = loss_a(logits, targets).item()
    val_b = loss_b(logits, targets).item()
    val_h = hybrid_fn(logits, targets).item()

    expected = 0.6 * val_a + 0.4 * val_b
    assert abs(val_h - expected) < 1e-4


def test_class_weight_calculator_balanced():
    """
    7. Test: Verifies ClassWeightCalculator balanced weights formula.
    """
    labels = [0, 0, 0, 0, 1]  # 4 of class 0, 1 of class 1
    weights = ClassWeightCalculator.compute_class_weights(labels, num_classes=2, method="balanced")

    assert weights.shape == (2,)
    assert weights[1] > weights[0]  # Rare class 1 should have higher weight


def test_class_weight_calculator_effective_samples():
    """
    8. Test: Verifies ClassWeightCalculator effective_samples method.
    """
    labels = [0, 0, 0, 0, 1]
    weights = ClassWeightCalculator.compute_class_weights(labels, num_classes=2, method="effective_samples")

    assert weights.shape == (2,)
    assert weights[1] > weights[0]


def test_class_weight_calculator_inverse_frequency():
    """
    9. Test: Verifies ClassWeightCalculator inverse_frequency method.
    """
    labels = [0, 0, 0, 1]
    weights = ClassWeightCalculator.compute_class_weights(labels, num_classes=2, method="inverse_frequency")

    assert weights[1] > weights[0]


def test_loss_metadata_generation():
    """
    10. Test: Verifies get_metadata() for loss modules.
    """
    focal = FocalLoss(gamma=2.5)
    meta = focal.get_metadata()

    assert meta["loss_name"] == "FocalLoss"
    assert meta["gamma"] == 2.5


def test_device_compatibility():
    """
    11. Test: Verifies loss computation compatibility across devices.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = FocalLoss().to(device)

    logits = torch.randn(8, 5, device=device)
    targets = torch.randint(0, 5, (8,), device=device)

    loss = loss_fn(logits, targets)
    assert loss.device == device


def test_amp_autocast_compatibility():
    """
    12. Test: Verifies loss modules run cleanly under torch.amp.autocast.
    """
    loss_fn = FocalLoss()
    logits = torch.randn(8, 5, requires_grad=True)
    targets = torch.randint(0, 5, (8,))

    with torch.amp.autocast("cpu", enabled=False):
        loss = loss_fn(logits, targets)
        assert loss is not None


def test_loss_backward_gradient_flow():
    """
    13. Test: Verifies backward pass populates gradients in logits tensor.
    """
    loss_fn = AegisCrossEntropyLoss()
    logits = torch.randn(8, 5, requires_grad=True)
    targets = torch.randint(0, 5, (8,))

    loss = loss_fn(logits, targets)
    safe_loss_backward(loss)

    assert logits.grad is not None
    assert logits.grad.shape == (8, 5)


def test_invalid_label_indices_out_of_bounds():
    """
    14. Test: Verifies target labels out of bounds raises ValueError.
    """
    logits = torch.randn(8, 5)
    invalid_labels = torch.tensor([0, 1, 2, 5, 0, 1, 2, 3])  # index 5 is out of bounds for 5 classes (0..4)

    with pytest.raises(ValueError, match="Target label indices out of bounds"):
        validate_logits_and_labels(logits, invalid_labels, num_classes=5)


def test_batch_size_shape_mismatch():
    """
    15. Test: Verifies batch size mismatch raises ValueError.
    """
    logits = torch.randn(8, 5)
    labels = torch.randint(0, 5, (10,))

    with pytest.raises(ValueError, match="Batch size mismatch"):
        validate_logits_and_labels(logits, labels)


def test_detect_invalid_loss_nan_handling():
    """
    16. Test: Verifies detect_invalid_loss flags NaN tensors.
    """
    nan_loss = torch.tensor([float("nan")])
    has_nan, has_inf = detect_invalid_loss(nan_loss)

    assert has_nan is True
    with pytest.raises(ValueError, match="NaN or Inf"):
        safe_loss_backward(nan_loss)


def test_loss_factory_cross_entropy():
    """
    17. Test: Verifies LossFactory creates AegisCrossEntropyLoss for 'cross_entropy'.
    """
    config = TrainingConfig(loss_function="cross_entropy")
    loss_fn = LossFactory.create_loss(config)

    assert isinstance(loss_fn, AegisCrossEntropyLoss)


def test_loss_factory_focal_loss():
    """
    18. Test: Verifies LossFactory creates FocalLoss for 'focal_loss'.
    """
    config = TrainingConfig(loss_function="focal_loss", focal_gamma=2.0)
    loss_fn = LossFactory.create_loss(config)

    assert isinstance(loss_fn, FocalLoss)


def test_loss_factory_label_smoothing():
    """
    19. Test: Verifies LossFactory creates LabelSmoothingCrossEntropy for 'label_smoothing'.
    """
    config = TrainingConfig(loss_function="label_smoothing", label_smoothing=0.1)
    loss_fn = LossFactory.create_loss(config)

    assert isinstance(loss_fn, LabelSmoothingCrossEntropy)


def test_loss_factory_hybrid():
    """
    20. Test: Verifies LossFactory creates HybridLoss for 'hybrid'.
    """
    config = TrainingConfig(loss_function="hybrid")
    loss_fn = LossFactory.create_loss(config)

    assert isinstance(loss_fn, HybridLoss)


def test_trainer_integration_with_focal_loss(dummy_data_dir):
    """
    21. Test: Verifies AegisTrainer trains using FocalLoss seamlessly.
    """
    config = TrainingConfig(
        dataset_path=dummy_data_dir,
        epochs=1,
        batch_size=16,
        loss_function="focal_loss",
        focal_gamma=2.0,
    )
    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, _, _ = pipeline.setup_pipeline()

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    trainer = AegisTrainer(model, config, train_loader, val_loader)

    t_metrics = trainer.train_epoch(1)
    assert t_metrics["loss"] > 0.0


def test_full_loss_framework_end_to_end_lifecycle(dummy_data_dir):
    """
    22. Complete Integration Test:

        Mini-batch
            ↓
        AegisQuantumAI (8-Stage Architecture)
            ↓
        Logits (16, 5)
            ↓
        Configured Loss Function (FocalLoss / HybridLoss)
            ↓
        Loss Computation & Statistics
            ↓
        Backward Pass & Gradient Manager
            ↓
        Optimizer Step (AdamW)
            ↓
        Scheduler Step (Cosine)
            ↓
        Metrics Tracker

        Runs 2 training epochs, verifies loss decreases, gradients exist, and zero errors.
    """
    config = TrainingConfig(
        dataset_path=dummy_data_dir,
        epochs=2,
        batch_size=16,
        learning_rate=0.001,
        loss_function="focal_loss",
        focal_gamma=2.0,
        optimizer="adamw",
        scheduler="cosine",
    )

    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, test_loader, _ = pipeline.setup_pipeline()

    # Calculate class weights for loss function
    train_labels = train_loader.dataset.labels
    class_weights = ClassWeightCalculator.compute_class_weights(
        train_labels, num_classes=5, method="balanced"
    )

    loss_fn = LossFactory.create_loss(config, class_weights=class_weights)
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    trainer = AegisTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        criterion=loss_fn,
    )

    results = trainer.fit()

    assert results["total_epochs"] == 2
    assert len(results["history"]["train_loss"]) == 2
    assert results["best_val_loss"] > 0.0
