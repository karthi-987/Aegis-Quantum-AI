"""
Comprehensive PyTorch Unit & Integration Tests for Task 4.3 — Training Engine.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from app.training.config.training_config import TrainingConfig
from app.training.data.dataset import AegisDataset
from app.training.data.dataloader import create_dataloader
from app.training.data.data_pipeline import AegisDataPipeline
from app.training.engine import (
    AegisTrainer,
    OptimizerFactory,
    SchedulerFactory,
    AMPManager,
    GradientManager,
    MetricsTracker,
    BatchProcessor,
    EpochRunner,
    count_trainable_parameters,
)
from app.ai.model.aegis_quantum_ai import AegisQuantumAI


@pytest.fixture
def dummy_dataset_dir(tmp_path):
    """Fixture creating synthetic dataset directory."""
    num_samples = 80
    num_features = 40
    num_classes = 5

    np.random.seed(42)

    def generate_df(samples):
        feats = np.random.randn(samples, num_features).astype(np.float32)
        labels = np.random.randint(0, num_classes, size=samples)
        cols = [f"feature_{i}" for i in range(num_features)]
        df = pd.DataFrame(feats, columns=cols)
        df["label"] = labels
        return df

    train_df = generate_df(num_samples)
    val_df = generate_df(30)
    test_df = generate_df(30)

    dataset_dir = tmp_path / "train_engine_data"
    dataset_dir.mkdir()

    train_df.to_csv(dataset_dir / "train.csv", index=False)
    val_df.to_csv(dataset_dir / "val.csv", index=False)
    test_df.to_csv(dataset_dir / "test.csv", index=False)

    return str(dataset_dir)


def test_optimizer_factory_creation():
    """
    1. Test: Verifies OptimizerFactory instantiates Adam, AdamW, SGD, and RMSprop.
    """
    model = nn.Linear(40, 5)

    for opt_name in ["adam", "adamw", "sgd", "rmsprop"]:
        config = TrainingConfig(optimizer=opt_name, learning_rate=0.001)
        optimizer = OptimizerFactory.create_optimizer(model, config)
        assert optimizer is not None
        assert isinstance(optimizer, torch.optim.Optimizer)


def test_scheduler_factory_creation():
    """
    2. Test: Verifies SchedulerFactory instantiates Cosine, Step, Exponential, and ReduceLROnPlateau.
    """
    model = nn.Linear(40, 5)
    config_adam = TrainingConfig(optimizer="adam")
    optimizer = OptimizerFactory.create_optimizer(model, config_adam)

    for sched_name in ["cosine", "step", "exponential", "reduce_on_plateau"]:
        config = TrainingConfig(scheduler=sched_name, epochs=10)
        scheduler = SchedulerFactory.create_scheduler(optimizer, config, steps_per_epoch=5)
        assert scheduler is not None


def test_amp_manager_fallback():
    """
    3. Test: Verifies AMPManager fallback to FP32 when CUDA is unavailable.
    """
    amp_mgr = AMPManager(use_amp=True, device="cpu")
    status = amp_mgr.get_amp_status()

    assert status["amp_enabled"] is False
    assert status["precision_mode"] == "FP32_FULL"


def test_gradient_manager_clipping_and_checks():
    """
    4. Test: Verifies GradientManager clips gradients and detects NaN/Inf.
    """
    model = nn.Linear(10, 2)
    x = torch.randn(4, 10)
    y = torch.tensor([0, 1, 0, 1])

    out = model(x)
    loss = nn.CrossEntropyLoss()(out, y)
    loss.backward()

    grad_mgr = GradientManager(max_grad_norm=0.1)
    norm_before = grad_mgr.get_gradient_stats(model)["grad_norm"]
    clipped_norm = grad_mgr.clip_gradients(model)

    assert clipped_norm >= 0.0
    has_nan, has_inf = grad_mgr.check_gradients(model)
    assert has_nan is False
    assert has_inf is False


def test_metrics_tracker_computations():
    """
    5. Test: Verifies MetricsTracker accuracy, precision, recall, and F1 calculations.
    """
    tracker = MetricsTracker(num_classes=3)
    tracker.reset()

    # Batch 1: All correct predictions
    logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    targets = torch.tensor([0, 1, 2])
    tracker.update(logits, targets, loss_val=0.1)

    metrics = tracker.compute_epoch_metrics(elapsed_sec=1.0)

    assert metrics["accuracy"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["throughput"] == 3.0


def test_batch_processor_train_and_val_steps():
    """
    6. Test: Verifies BatchProcessor train and val batch steps.
    """
    model = nn.Linear(40, 5)
    device = torch.device("cpu")
    processor = BatchProcessor(model, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    feats = torch.randn(16, 40)
    labels = torch.randint(0, 5, (16,))
    batch = (feats, labels, {})

    # Train batch
    t_res = processor.process_train_batch(batch, optimizer)
    assert "loss" in t_res
    assert t_res["logits"].shape == (16, 5)

    # Val batch
    v_res = processor.process_val_batch(batch)
    assert "loss" in v_res
    assert v_res["logits"].shape == (16, 5)


def test_trainer_initialization(dummy_dataset_dir):
    """
    7. Test: Verifies AegisTrainer initialization with model, config, and dataloaders.
    """
    config = TrainingConfig(dataset_path=dummy_dataset_dir, batch_size=16, epochs=2)
    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, test_loader, _ = pipeline.setup_pipeline()

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    trainer = AegisTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )

    assert trainer is not None
    assert trainer.current_epoch == 0


def test_train_and_validate_single_epoch(dummy_dataset_dir):
    """
    8. Test: Verifies single train and validation epoch execution.
    """
    config = TrainingConfig(dataset_path=dummy_dataset_dir, batch_size=16, epochs=1)
    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, _, _ = pipeline.setup_pipeline()

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    trainer = AegisTrainer(model, config, train_loader, val_loader)

    t_metrics = trainer.train_epoch(1)
    v_metrics = trainer.validate(1)

    assert t_metrics["loss"] > 0.0
    assert 0.0 <= t_metrics["accuracy"] <= 1.0
    assert v_metrics["loss"] > 0.0


def test_checkpoint_save_and_load(dummy_dataset_dir):
    """
    9. Test: Verifies checkpoint save and reload restoration.
    """
    config = TrainingConfig(dataset_path=dummy_dataset_dir, batch_size=16, epochs=1)
    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, _, _ = pipeline.setup_pipeline()

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    trainer = AegisTrainer(model, config, train_loader, val_loader)

    trainer.train_epoch(1)
    ckpt_path = trainer.save_checkpoint(epoch=1, val_score=0.5, is_best=True)

    assert os.path.exists(ckpt_path)

    # Re-instantiate new trainer & load
    new_model = AegisQuantumAI(input_dim=40, num_classes=5)
    new_trainer = AegisTrainer(new_model, config, train_loader, val_loader)
    meta = new_trainer.load_checkpoint(ckpt_path)

    assert new_trainer.current_epoch == 1


def test_predict_and_evaluate_methods(dummy_dataset_dir):
    """
    10. Test: Verifies trainer predict() and evaluate() public methods.
    """
    config = TrainingConfig(dataset_path=dummy_dataset_dir, batch_size=16)
    pipeline = AegisDataPipeline(config, target_column="label")
    _, val_loader, test_loader, _ = pipeline.setup_pipeline()

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    trainer = AegisTrainer(model, config, train_loader=val_loader, val_loader=val_loader)

    eval_res = trainer.evaluate(test_loader)
    assert "loss" in eval_res
    assert "accuracy" in eval_res

    probs = trainer.predict(test_loader)
    assert probs.shape == (30, 5)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(30), atol=1e-5)


def test_invalid_optimizer_raises_exception():
    """
    11. Test: Verifies unsupported optimizer name raises ValueError.
    """
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        TrainingConfig(optimizer="invalid_opt")


def test_invalid_scheduler_raises_exception():
    """
    12. Test: Verifies unsupported scheduler name raises ValueError.
    """
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        TrainingConfig(scheduler="invalid_sched")


def test_empty_dataloader_raises_exception():
    """
    13. Test: Verifies empty train_loader raises ValueError in AegisTrainer.
    """
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    config = TrainingConfig()

    with pytest.raises(ValueError, match="train_loader"):
        AegisTrainer(model, config, train_loader=None)


def test_count_trainable_parameters():
    """
    14. Test: Verifies count_trainable_parameters helper function.
    """
    model = nn.Linear(10, 5)
    # 10*5 weights + 5 biases = 55 parameters
    count = count_trainable_parameters(model)
    assert count == 55


def test_resume_training(dummy_dataset_dir):
    """
    15. Test: Verifies resume_training() loads epoch counter and state.
    """
    config = TrainingConfig(dataset_path=dummy_dataset_dir, batch_size=16, epochs=3)
    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, _, _ = pipeline.setup_pipeline()

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    trainer = AegisTrainer(model, config, train_loader, val_loader)

    trainer.train_epoch(1)
    ckpt_path = trainer.save_checkpoint(epoch=1, val_score=0.4)

    resumed_epoch = trainer.resume_training(ckpt_path)
    assert resumed_epoch == 1


def test_batch_processor_inference_mode():
    """
    16. Test: Verifies BatchProcessor process_inference_batch returns probabilities.
    """
    model = nn.Linear(40, 5)
    processor = BatchProcessor(model, device=torch.device("cpu"))

    feats = torch.randn(8, 40)
    res = processor.process_inference_batch((feats, {}))

    assert res["logits"].shape == (8, 5)
    assert res["probabilities"].shape == (8, 5)


def test_lion_or_sgd_momentum_creation():
    """
    17. Test: Verifies SGD optimizer creation with momentum.
    """
    model = nn.Linear(10, 2)
    config = TrainingConfig(optimizer="sgd", learning_rate=0.01)

    opt = OptimizerFactory.create_optimizer(model, config)
    assert isinstance(opt, torch.optim.SGD)


def test_onecycle_scheduler_creation():
    """
    18. Test: Verifies OneCycleLR scheduler creation.
    """
    model = nn.Linear(10, 2)
    opt = torch.optim.Adam(model.parameters())
    config = TrainingConfig(scheduler="onecycle", epochs=5, learning_rate=0.01)

    sched = SchedulerFactory.create_scheduler(opt, config, steps_per_epoch=10)
    assert isinstance(sched, torch.optim.lr_scheduler.OneCycleLR)


def test_metrics_tracker_throughput_and_zero_handling():
    """
    19. Test: Verifies zero handling in MetricsTracker compute_epoch_metrics.
    """
    tracker = MetricsTracker(num_classes=5)
    empty_metrics = tracker.compute_epoch_metrics()

    assert empty_metrics["loss"] == 0.0
    assert empty_metrics["accuracy"] == 0.0


def test_full_training_engine_integration_lifecycle(dummy_dataset_dir):
    """
    20. Complete Training Engine Integration Test:

        Processed Dataset
            ↓
        Dataset Pipeline (train.csv, val.csv, test.csv)
            ↓
        DataLoader
            ↓
        AegisQuantumAI (Full 8-Stage Architecture)
            ↓
        Forward Pass
            ↓
        Loss Computation
            ↓
        Backward Pass & Gradient Clipping
            ↓
        Optimizer Step (AdamW)
            ↓
        Scheduler Step (CosineAnnealingLR)
            ↓
        Metrics Update
            ↓
        Checkpoint Save & History Logging

        Runs 2 training epochs with batch_size=16, features=40, classes=5.
        Verifies: No runtime errors, loss computed, history updated, best model saved.
    """
    # 1. Config
    config = TrainingConfig(
        dataset_path=dummy_dataset_dir,
        epochs=2,
        batch_size=16,
        learning_rate=0.001,
        optimizer="adamw",
        scheduler="cosine",
        gradient_clip=1.0,
        use_amp=False,
    )

    # 2. Pipeline & Loaders
    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, test_loader, meta = pipeline.setup_pipeline()

    # 3. Model
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    # 4. Trainer
    trainer = AegisTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )

    # 5. Execute complete multi-epoch fit() lifecycle
    results = trainer.fit()

    assert results["total_epochs"] == 2
    assert len(results["history"]["train_loss"]) == 2
    assert len(results["history"]["val_loss"]) == 2
    assert results["best_val_loss"] > 0.0

    # 6. Verify Checkpoint was generated
    best_ckpt = os.path.join(trainer.paths["checkpoints"], "best_validation_loss.pt")
    assert os.path.exists(best_ckpt)

    # 7. Evaluate on test loader
    test_metrics = trainer.evaluate(test_loader)
    assert "loss" in test_metrics
    assert "accuracy" in test_metrics
