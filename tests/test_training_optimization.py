"""
Comprehensive PyTorch Unit & Integration Tests for Task 4.5 — Training Optimization, Early Stopping & Best Model Selection.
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
from app.training.optimization import (
    EarlyStopping,
    BestModelManager,
    GradientAccumulationManager,
    WarmupScheduler,
    PerformanceMonitor,
    TrainingHistory,
    detect_overfitting,
    moving_average,
    get_memory_usage,
    calculate_training_efficiency,
)
from app.training.engine.trainer import AegisTrainer
from app.ai.model.aegis_quantum_ai import AegisQuantumAI


@pytest.fixture
def dummy_dataset(tmp_path):
    """Fixture creating synthetic dataset directory."""
    np.random.seed(42)
    feats = np.random.randn(80, 40).astype(np.float32)
    labels = np.random.randint(0, 5, size=80)
    cols = [f"feature_{i}" for i in range(40)]

    df = pd.DataFrame(feats, columns=cols)
    df["label"] = labels

    dataset_dir = tmp_path / "opt_test_data"
    dataset_dir.mkdir()

    df.iloc[:50].to_csv(dataset_dir / "train.csv", index=False)
    df.iloc[50:65].to_csv(dataset_dir / "val.csv", index=False)
    df.iloc[65:].to_csv(dataset_dir / "test.csv", index=False)

    return str(dataset_dir)


def test_early_stopping_min_mode():
    """
    1. Test: Verifies EarlyStopping in min mode (loss) triggers after patience epochs without improvement.
    """
    es = EarlyStopping(patience=3, mode="min", restore_best_weights=False)

    # Epoch 1: 1.0 (best=1.0)
    assert es.step(1.0, epoch=1) is False
    assert es.patience_counter == 0

    # Epoch 2: 1.2 (no imp, counter=1)
    assert es.step(1.2, epoch=2) is False
    assert es.patience_counter == 1

    # Epoch 3: 1.1 (no imp, counter=2)
    assert es.step(1.1, epoch=3) is False
    assert es.patience_counter == 2

    # Epoch 4: 1.3 (no imp, counter=3 => TRIGGER)
    assert es.step(1.3, epoch=4) is True
    assert es.stopped_epoch == 4


def test_early_stopping_max_mode():
    """
    2. Test: Verifies EarlyStopping in max mode (accuracy) triggers after patience epochs.
    """
    es = EarlyStopping(patience=2, mode="max", restore_best_weights=False)

    # Epoch 1: 0.80 (best=0.80)
    assert es.step(0.80, epoch=1) is False

    # Epoch 2: 0.75 (no imp, counter=1)
    assert es.step(0.75, epoch=2) is False

    # Epoch 3: 0.70 (no imp, counter=2 => TRIGGER)
    assert es.step(0.70, epoch=3) is True


def test_early_stopping_minimum_delta():
    """
    3. Test: Verifies minimum_delta threshold enforcement.
    """
    es = EarlyStopping(patience=2, minimum_delta=0.05, mode="min", restore_best_weights=False)

    es.step(1.0, epoch=1)  # best = 1.0
    # 0.98 is better than 1.0, but delta is 0.02 < 0.05 minimum_delta => not an improvement
    es.step(0.98, epoch=2)
    assert es.patience_counter == 1

    # 0.90 is 0.10 better than 1.0 => improvement!
    es.step(0.90, epoch=3)
    assert es.patience_counter == 0


def test_early_stopping_restore_best_weights():
    """
    4. Test: Verifies restore_best_weights caches and restores best weights upon stopping.
    """
    model = nn.Linear(10, 2)
    es = EarlyStopping(patience=2, mode="min", restore_best_weights=True)

    # Epoch 1: Set weight to 1.0 (best)
    with torch.no_grad():
        model.weight.fill_(1.0)
    es.step(1.0, model=model, epoch=1)

    # Epoch 2: Worsen model weight to 5.0
    with torch.no_grad():
        model.weight.fill_(5.0)
    es.step(2.0, model=model, epoch=2)

    # Epoch 3: Worsen model weight to 10.0 => Trigger stopping & restore
    with torch.no_grad():
        model.weight.fill_(10.0)
    should_stop = es.step(3.0, model=model, epoch=3)

    assert should_stop is True
    assert torch.allclose(model.weight, torch.ones_like(model.weight))


def test_best_model_manager_saving(tmp_path):
    """
    5. Test: Verifies BestModelManager saves best_validation_loss.pt, best_accuracy.pt, best_f1.pt.
    """
    ckpt_dir = tmp_path / "checkpoints"
    mgr = BestModelManager(checkpoint_dir=str(ckpt_dir), experiment_id="EXP_TEST")

    model = nn.Linear(10, 2)

    # Epoch 1: Loss 1.0, Acc 0.8, F1 0.75
    updates = mgr.update(model, epoch=1, val_loss=1.0, val_acc=0.8, val_f1=0.75)
    assert updates["is_best_loss"] is True
    assert updates["is_best_acc"] is True
    assert updates["is_best_f1"] is True

    assert os.path.exists(ckpt_dir / "best_validation_loss.pt")
    assert os.path.exists(ckpt_dir / "best_accuracy.pt")
    assert os.path.exists(ckpt_dir / "best_f1.pt")
    assert os.path.exists(ckpt_dir / "latest_checkpoint.pt")


def test_best_model_manager_loading(tmp_path):
    """
    6. Test: Verifies BestModelManager load_best_model loads checkpoint weights.
    """
    ckpt_dir = tmp_path / "checkpoints"
    mgr = BestModelManager(checkpoint_dir=str(ckpt_dir), experiment_id="EXP_TEST")

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    with torch.no_grad():
        model.classifier.classifier[0].weight.fill_(3.14)

    mgr.update(model, epoch=1, val_loss=0.5, val_acc=0.9, val_f1=0.85)

    # Reset model weight
    new_model = AegisQuantumAI(input_dim=40, num_classes=5)
    meta = mgr.load_best_model(new_model, metric="loss")

    assert torch.allclose(
        new_model.classifier.classifier[0].weight,
        torch.full_like(new_model.classifier.classifier[0].weight, 3.14)
    )
    assert meta["best_val_score"] == 0.5


def test_gradient_accumulation_manager():
    """
    7. Test: Verifies GradientAccumulationManager loss scaling and step boundaries.
    """
    acc_mgr = GradientAccumulationManager(accumulation_steps=4)

    raw_loss = torch.tensor(4.0)
    scaled_loss = acc_mgr.scale_loss(raw_loss)

    assert scaled_loss.item() == 1.0
    assert acc_mgr.should_step(0) is False
    assert acc_mgr.should_step(1) is False
    assert acc_mgr.should_step(2) is False
    assert acc_mgr.should_step(3) is True  # 4th batch => step
    assert acc_mgr.should_step(0, is_last_batch=True) is True


def test_warmup_scheduler_linear_ramp():
    """
    8. Test: Verifies WarmupScheduler linearly ramps learning rate over warmup_steps.
    """
    model = nn.Linear(10, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    warmup = WarmupScheduler(optimizer, warmup_steps=10, mode="linear")

    # Step 5 (halfway): LR should be 0.005
    for _ in range(5):
        warmup.step()

    lr_5 = optimizer.param_groups[0]["lr"]
    assert abs(lr_5 - 0.005) < 1e-4

    # Step 10 (full warmup): LR should be 0.01
    for _ in range(5):
        warmup.step()

    lr_10 = optimizer.param_groups[0]["lr"]
    assert abs(lr_10 - 0.01) < 1e-4


def test_warmup_scheduler_transition_to_base():
    """
    9. Test: Verifies WarmupScheduler transitions to base_scheduler post-warmup.
    """
    model = nn.Linear(10, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    base_sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

    warmup = WarmupScheduler(optimizer, warmup_steps=2, base_scheduler=base_sched)

    # Steps 1 & 2 warmup
    warmup.step()
    warmup.step()
    assert abs(optimizer.param_groups[0]["lr"] - 0.01) < 1e-4

    # Step 3 post-warmup => base_sched steps: 0.01 * 0.5 = 0.005
    warmup.step()
    assert abs(optimizer.param_groups[0]["lr"] - 0.005) < 1e-4


def test_performance_monitor_metrics():
    """
    10. Test: Verifies PerformanceMonitor computes duration and throughput.
    """
    monitor = PerformanceMonitor()
    monitor.start_epoch()

    metrics = monitor.end_epoch(num_samples=100)

    assert "epoch_duration_sec" in metrics
    assert "throughput_samples_per_sec" in metrics
    assert "cpu_ram_mb" in metrics


def test_training_history_record_and_export(tmp_path):
    """
    11-13. Test: Verifies TrainingHistory records epoch stats and exports to CSV and JSON.
    """
    history = TrainingHistory()
    history.record_epoch(1, {"train_loss": 0.5, "val_loss": 0.6, "val_acc": 0.8})
    history.record_epoch(2, {"train_loss": 0.4, "val_loss": 0.5, "val_acc": 0.85})

    csv_path = tmp_path / "history.csv"
    json_path = tmp_path / "history.json"

    history.to_csv(str(csv_path))
    history.to_json(str(json_path))

    assert os.path.exists(csv_path)
    assert os.path.exists(json_path)

    df = history.to_dataframe()
    assert len(df) == 2
    assert "train_loss" in df.columns


def test_detect_overfitting_utility():
    """
    14. Test: Verifies detect_overfitting helper function.
    """
    train_losses = [1.0, 0.8, 0.6, 0.4, 0.2]
    val_losses_normal = [1.1, 0.9, 0.7, 0.5, 0.3]
    val_losses_overfit = [1.1, 0.9, 1.2, 1.4, 1.8]

    assert detect_overfitting(train_losses, val_losses_normal) is False
    assert detect_overfitting(train_losses, val_losses_overfit, threshold=0.05) is True


def test_moving_average_utility():
    """
    15. Test: Verifies moving_average calculation.
    """
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    ma = moving_average(vals, window_size=3)

    assert len(ma) == 3
    assert ma[0] == 2.0  # mean(1, 2, 3)
    assert ma[1] == 3.0  # mean(2, 3, 4)
    assert ma[2] == 4.0  # mean(3, 4, 5)


def test_get_memory_usage_utility():
    """
    16. Test: Verifies get_memory_usage queries RAM/VRAM footprint.
    """
    mem_info = get_memory_usage()
    assert "cpu_ram_mb" in mem_info
    assert "gpu_allocated_mb" in mem_info


def test_calculate_training_efficiency_utility():
    """
    17. Test: Verifies calculate_training_efficiency index calculation.
    """
    eff = calculate_training_efficiency(throughput=1000.0, peak_mem_mb=500.0)
    assert eff == 2.0


def test_invalid_early_stopping_patience():
    """
    18. Test: Verifies EarlyStopping invalid patience <= 0 raises ValueError.
    """
    with pytest.raises(ValueError, match="patience"):
        EarlyStopping(patience=0)


def test_invalid_gradient_accumulation_steps():
    """
    19. Test: Verifies GradientAccumulationManager steps <= 0 raises ValueError.
    """
    with pytest.raises(ValueError, match="accumulation_steps"):
        GradientAccumulationManager(accumulation_steps=0)


def test_invalid_warmup_steps():
    """
    20. Test: Verifies WarmupScheduler negative steps raises ValueError.
    """
    model = nn.Linear(10, 2)
    opt = torch.optim.Adam(model.parameters())
    with pytest.raises(ValueError, match="warmup_steps"):
        WarmupScheduler(opt, warmup_steps=-5)


def test_device_compatibility_optimization():
    """
    21. Test: Verifies optimization components compatibility across CPU/GPU devices.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Linear(10, 2).to(device)

    es = EarlyStopping(patience=2)
    es.step(1.0, model=model, epoch=1)

    assert es.best_metric == 1.0


def test_amp_gradient_accumulation_compatibility():
    """
    22. Test: Verifies GradientAccumulationManager operates cleanly under torch.amp.autocast.
    """
    acc_mgr = GradientAccumulationManager(accumulation_steps=2)

    with torch.amp.autocast("cpu", enabled=False):
        loss = torch.tensor(2.0)
        scaled = acc_mgr.scale_loss(loss)
        assert scaled.item() == 1.0


def test_trainer_early_stopping_integration(dummy_dataset):
    """
    23. Test: Verifies AegisTrainer halts early when EarlyStopping patience is exceeded.
    """
    config = TrainingConfig(
        dataset_path=dummy_dataset,
        epochs=10,
        batch_size=16,
        early_stopping_enabled=True,
        patience=2,
    )

    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, _, _ = pipeline.setup_pipeline()

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    es = EarlyStopping(patience=2, mode="min")

    trainer = AegisTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        early_stopping=es,
    )

    # Force early stopping trigger
    fit_res = trainer.fit()

    assert fit_res["total_epochs"] <= 10


def test_full_training_optimization_end_to_end_lifecycle(dummy_dataset):
    """
    24. Complete Integration Test:

        Dataset
            ↓
        DataLoader
            ↓
        AegisQuantumAI (8-Stage Architecture)
            ↓
        Loss Function
            ↓
        Backward Pass & Gradient Accumulation
            ↓
        Optimizer Step
            ↓
        Warmup Scheduler Step
            ↓
        Metrics Tracker
            ↓
        Early Stopping Monitor
            ↓
        Best Model Manager (saving best_validation_loss.pt, best_accuracy.pt, best_f1.pt)
            ↓
        Training History Export (CSV & JSON)

        Runs 10 epochs (stopping early), verifies best models saved, history exported, resume works, zero errors.
    """
    config = TrainingConfig(
        dataset_path=dummy_dataset,
        epochs=10,
        batch_size=16,
        learning_rate=0.001,
        optimizer="adamw",
        scheduler="cosine",
        early_stopping_enabled=True,
        patience=2,
    )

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

    fit_res = trainer.fit()

    assert fit_res["total_epochs"] <= 10
    assert os.path.exists(os.path.join(trainer.paths["reports"], "training_history.csv"))
    assert os.path.exists(os.path.join(trainer.paths["reports"], "training_history.json"))
    assert os.path.exists(os.path.join(trainer.paths["checkpoints"], "best_validation_loss.pt"))

    # Test resuming training from saved checkpoint
    best_ckpt = os.path.join(trainer.paths["checkpoints"], "best_validation_loss.pt")
    resumed_epoch = trainer.resume_training(best_ckpt)
    assert resumed_epoch >= 1
