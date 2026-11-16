"""
Comprehensive PyTorch Unit & Integration Tests for Task 5.6 — Experiment Tracking & Reproducibility.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch

from app.experiments import (
    ExperimentManager,
    ExperimentTracker,
    RunMetadataCollector,
    ArtifactManager,
    HyperparameterLogger,
    ReproducibilitySeedManager,
    EnvironmentLogger,
    ConfigSnapshot,
    ExperimentDatabase,
    ensure_dir,
    validate_experiment_id,
    safe_serialize_json,
    safe_load_json,
    compress_artifact_dir,
    pretty_print_metadata,
)
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.training.config.training_config import TrainingConfig


@pytest.fixture
def temp_exp_dir(tmp_path):
    """Fixture creating temporary experiment base directory."""
    d = tmp_path / "exp_base"
    d.mkdir()
    return str(d)


# --- SEED & REPRODUCIBILITY TESTS ---

def test_seed_manager_reproducibility():
    """1. Test: Verifies ReproducibilitySeedManager deterministic execution."""
    mgr1 = ReproducibilitySeedManager(seed=777)
    val1 = np.random.rand()
    t1 = torch.randn(2, 2)

    mgr2 = ReproducibilitySeedManager(seed=777)
    val2 = np.random.rand()
    t2 = torch.randn(2, 2)

    assert val1 == val2
    assert torch.equal(t1, t2)


def test_seed_manager_get_info():
    """2. Test: Verifies get_seed_info dictionary."""
    mgr = ReproducibilitySeedManager(seed=42)
    info = mgr.get_seed_info()
    assert info["python_seed"] == 42
    assert info["deterministic_flag"] is True


# --- RUN METADATA TESTS ---

def test_run_metadata_collector():
    """3. Test: Verifies RunMetadataCollector collects platform & framework details."""
    meta = RunMetadataCollector.collect_metadata(run_name="test_run")
    assert meta["run_name"] == "test_run"
    assert "pytorch_version" in meta
    assert "os_platform" in meta
    assert "hostname" in meta


# --- ENVIRONMENT LOGGER TESTS ---

def test_environment_logger(temp_exp_dir):
    """4. Test: Verifies EnvironmentLogger captures environment.json and packages.txt."""
    paths = EnvironmentLogger.capture_environment(output_dir=temp_exp_dir)
    assert os.path.exists(paths["environment_json"])
    assert os.path.exists(paths["packages_txt"])


# --- CONFIG SNAPSHOT TESTS ---

def test_config_snapshot(temp_exp_dir):
    """5. Test: Verifies ConfigSnapshot save and load snapshot."""
    train_cfg = TrainingConfig(epochs=2, batch_size=16)
    path = ConfigSnapshot.save_snapshot(training_config=train_cfg, output_dir=temp_exp_dir)

    assert os.path.exists(path)
    loaded = ConfigSnapshot.load_snapshot(path)
    assert "training_config" in loaded
    assert loaded["training_config"]["epochs"] == 2


# --- HYPERPARAMETER LOGGER TESTS ---

def test_hyperparameter_logger(temp_exp_dir):
    """6. Test: Verifies HyperparameterLogger exports hyperparameters.json."""
    logger = HyperparameterLogger(output_dir=temp_exp_dir)
    path = logger.log_hyperparameters({"lr": 0.001, "optimizer": "adamw"})

    assert os.path.exists(path)
    data = safe_load_json(path)
    assert data["lr"] == 0.001


# --- ARTIFACT MANAGER TESTS ---

def test_artifact_manager(temp_exp_dir):
    """7-8. Test: Verifies ArtifactManager saves categorized artifacts and zip compression."""
    mgr = ArtifactManager(experiment_dir=temp_exp_dir)

    p1 = mgr.save_artifact("checkpoints", "model.pt", "dummy_bytes")
    p2 = mgr.save_artifact("configs", "cfg.json", {"a": 1})
    p3 = mgr.save_artifact("telemetry", "log.csv", pd.DataFrame([{"loss": 0.5}]))

    assert os.path.exists(p1)
    assert os.path.exists(p2)
    assert os.path.exists(p3)

    zip_path = mgr.compress_experiment_artifacts()
    assert os.path.exists(zip_path)


# --- EXPERIMENT TRACKER TESTS ---

def test_experiment_tracker(temp_exp_dir):
    """9. Test: Verifies ExperimentTracker epoch logging."""
    tracker = ExperimentTracker(output_dir=temp_exp_dir)
    rec = tracker.log_epoch_metrics(
        epoch=1,
        train_metrics={"loss": 0.5, "accuracy": 0.8},
        val_metrics={"loss": 0.6, "accuracy": 0.75},
        learning_rate=0.001,
        duration_sec=2.5,
    )

    assert rec["epoch"] == 1
    assert os.path.exists(os.path.join(temp_exp_dir, "training_history.csv"))


# --- EXPERIMENT DATABASE TESTS ---

def test_experiment_database(temp_exp_dir):
    """10-14. Test: Verifies ExperimentDatabase indexing, search, filter, sorting, and leaderboard."""
    db_path = os.path.join(temp_exp_dir, "db.json")
    db = ExperimentDatabase(db_path=db_path)

    db.add_experiment({
        "experiment_id": "EXP_A",
        "algorithm": "optuna",
        "evaluation_metrics": {"accuracy": 0.92, "f1_macro": 0.90},
    })
    db.add_experiment({
        "experiment_id": "EXP_B",
        "algorithm": "random",
        "evaluation_metrics": {"accuracy": 0.95, "f1_macro": 0.94},
    })

    # Search
    search_res = db.search_experiments("optuna")
    assert len(search_res) == 1
    assert search_res[0]["experiment_id"] == "EXP_A"

    # Filter
    filtered = db.filter_experiments(min_accuracy=0.94)
    assert len(filtered) == 1
    assert filtered[0]["experiment_id"] == "EXP_B"

    # Leaderboard
    lb = db.get_leaderboard(metric="accuracy", top_k=2)
    assert lb[0]["experiment_id"] == "EXP_B"  # Highest accuracy first

    # Compare
    comp = db.compare_experiments(["EXP_A", "EXP_B"])
    assert len(comp) == 2


# --- UTILITY HELPERS TESTS ---

def test_experiment_utils_helpers():
    """15-16. Test: Verifies validate_experiment_id and pretty_print_metadata."""
    assert validate_experiment_id("EXP_123") is True
    assert validate_experiment_id("") is False

    meta = {"Key": "Value"}
    txt = pretty_print_metadata(meta)
    assert "Key" in txt


# --- MASTER EXPERIMENT MANAGER TESTS ---

def test_master_experiment_manager_lifecycle(temp_exp_dir):
    """
    17-20. Complete Integration Test:
        Experiment Creation
            ↓
        Metadata & Environment Logging
            ↓
        Seed Initialization
            ↓
        Epoch Tracking
            ↓
        Artifact Saving
            ↓
        Database Index Sync.
    """
    mgr = ExperimentManager(base_dir=temp_exp_dir, experiment_name="Aegis_Test_Run", seed=123)

    exp_id = mgr.create_experiment(
        hparams={"lr": 0.001, "batch_size": 32},
        configs={"training_config": {"epochs": 3}},
    )

    assert exp_id.startswith("EXP_")
    assert mgr.status == "RUNNING"
    assert os.path.exists(os.path.join(mgr.exp_dir, "environment.json"))
    assert os.path.exists(os.path.join(mgr.exp_dir, "hyperparameters.json"))

    # Log metrics
    mgr.tracker.log_epoch_metrics(1, {"loss": 0.4}, {"loss": 0.45}, learning_rate=0.001)

    # Finish run
    summary = mgr.finish_experiment(eval_metrics={"accuracy": 0.96}, status="COMPLETED")
    assert summary["status"] == "COMPLETED"

    # Verify DB update
    records = mgr.db.records
    assert any(r["experiment_id"] == exp_id for r in records)
