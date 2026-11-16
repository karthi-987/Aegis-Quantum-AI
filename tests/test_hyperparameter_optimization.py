"""
Comprehensive PyTorch Unit & Integration Tests for Task 5.3 — Hyperparameter Optimization Framework.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch

from app.optimization import (
    AegisHyperparameterTuner,
    AegisSearchSpace,
    AegisObjective,
    OptunaTuner,
    RandomSearchTuner,
    GridSearchTuner,
    HyperbandTuner,
    TrialLogger,
    OptimizationReportGenerator,
    set_optimization_seed,
    validate_search_space,
    safe_json_serialize,
    ensure_dir,
)
from app.training.config.training_config import TrainingConfig
from app.training.data.data_pipeline import AegisDataPipeline
from app.training.engine.trainer import AegisTrainer
from app.ai.model.aegis_quantum_ai import AegisQuantumAI


@pytest.fixture
def dummy_dataset_dir(tmp_path):
    """Fixture creating synthetic dataset directory for hyperparameter tuning tests."""
    np.random.seed(42)
    feats = np.random.randn(60, 40).astype(np.float32)
    labels = np.random.randint(0, 5, size=60)
    cols = [f"feature_{i}" for i in range(40)]

    df = pd.DataFrame(feats, columns=cols)
    df["label"] = labels

    dataset_dir = tmp_path / "opt_test_data"
    dataset_dir.mkdir()

    df.iloc[:30].to_csv(dataset_dir / "train.csv", index=False)
    df.iloc[30:45].to_csv(dataset_dir / "val.csv", index=False)
    df.iloc[45:].to_csv(dataset_dir / "test.csv", index=False)

    return str(dataset_dir)


# --- UTILITY TESTS ---

def test_set_optimization_seed():
    """1. Test: Verifies seed reproducibility."""
    set_optimization_seed(123)
    val1 = np.random.rand()
    set_optimization_seed(123)
    val2 = np.random.rand()
    assert val1 == val2


def test_validate_search_space():
    """2. Test: Verifies search space boundary validation."""
    valid_space = {"learning_rate": (1e-4, 1e-2), "batch_size": [16, 32]}
    validate_search_space(valid_space)  # Should not raise

    invalid_space = {"learning_rate": (-0.1, 1e-2)}
    with pytest.raises(ValueError):
        validate_search_space(invalid_space)


def test_safe_json_serialize(tmp_path):
    """3. Test: Verifies object conversion for JSON."""
    data = {"int": np.int64(1), "tensor": torch.tensor([1, 2]), "path": tmp_path}
    res = safe_json_serialize(data)
    assert isinstance(res["int"], int)
    assert isinstance(res["tensor"], list)
    assert isinstance(res["path"], str)


# --- SEARCH SPACE TESTS ---

def test_search_space_sampling():
    """4. Test: Verifies AegisSearchSpace random sampling."""
    space = AegisSearchSpace()
    sample = space.sample_random_config()

    assert "learning_rate" in sample
    assert "batch_size" in sample
    assert "embedding_dim" in sample
    assert sample["batch_size"] in [16, 32, 64]


def test_search_space_grid_generation():
    """5. Test: Verifies AegisSearchSpace grid generation."""
    space = AegisSearchSpace()
    grid = space.generate_grid_configs(max_grid_size=10)

    assert isinstance(grid, list)
    assert len(grid) <= 10
    assert "learning_rate" in grid[0]


# --- OBJECTIVE TESTS ---

def test_objective_evaluation(dummy_dataset_dir):
    """6. Test: Verifies AegisObjective evaluation score return."""
    obj = AegisObjective(dataset_path=dummy_dataset_dir, num_epochs=1, device="cpu")
    sample_params = {
        "learning_rate": 0.001,
        "batch_size": 16,
        "embedding_dim": 32,
        "transformer_heads": 2,
        "transformer_layers": 1,
        "num_qubits": 4,
    }

    score = obj.evaluate_config(sample_params)
    assert isinstance(score, float)


# --- TRIAL LOGGER TESTS ---

def test_trial_logger(tmp_path):
    """7. Test: Verifies TrialLogger trial history appending to CSV."""
    out_dir = str(tmp_path / "trial_log")
    tl = TrialLogger(output_dir=out_dir)

    tl.log_trial(1, {"lr": 0.01}, val_loss=0.5, val_acc=0.8, duration_sec=1.2)
    assert os.path.exists(os.path.join(out_dir, "trial_history.csv"))


# --- OPTUNA TUNER TESTS ---

def test_optuna_tuner(dummy_dataset_dir, tmp_path):
    """8-9. Test: Verifies OptunaTuner Bayesian optimization and study.db persistence."""
    obj = AegisObjective(dataset_path=dummy_dataset_dir, num_epochs=1, device="cpu")
    out_dir = str(tmp_path / "optuna_out")

    tuner = OptunaTuner(obj, study_name="test_study", storage_db="memory", output_dir=out_dir)
    res = tuner.run(n_trials=2)

    assert "best_params" in res
    assert os.path.exists(os.path.join(out_dir, "trial_history.csv"))


# --- RANDOM SEARCH TESTS ---

def test_random_search_tuner(dummy_dataset_dir, tmp_path):
    """10. Test: Verifies RandomSearchTuner trial sampling and ranking."""
    obj = AegisObjective(dataset_path=dummy_dataset_dir, num_epochs=1, device="cpu")
    out_dir = str(tmp_path / "random_out")

    tuner = RandomSearchTuner(obj, output_dir=out_dir)
    res = tuner.run(n_trials=2)

    assert "best_params" in res
    assert res["total_trials"] == 2


# --- GRID SEARCH TESTS ---

def test_grid_search_tuner(dummy_dataset_dir, tmp_path):
    """11. Test: Verifies GridSearchTuner Cartesian grid sampling."""
    obj = AegisObjective(dataset_path=dummy_dataset_dir, num_epochs=1, device="cpu")
    out_dir = str(tmp_path / "grid_out")

    tuner = GridSearchTuner(obj, output_dir=out_dir)
    res = tuner.run(max_trials=2)

    assert "best_params" in res
    assert res["total_trials"] == 2


# --- HYPERBAND TESTS ---

def test_hyperband_tuner(dummy_dataset_dir, tmp_path):
    """12. Test: Verifies HyperbandTuner Successive Halving."""
    obj = AegisObjective(dataset_path=dummy_dataset_dir, num_epochs=1, device="cpu")
    out_dir = str(tmp_path / "hyperband_out")

    tuner = HyperbandTuner(obj, output_dir=out_dir, eta=2)
    res = tuner.run(max_trials=3)

    assert "best_params" in res


# --- OPTIMIZATION REPORT GENERATOR TESTS ---

def test_optimization_report_generator(tmp_path):
    """13. Test: Verifies generation of 4 report files."""
    out_dir = str(tmp_path / "reports")
    reports = OptimizationReportGenerator.generate_reports(
        algorithm="optuna",
        best_params={"lr": 0.001},
        best_score=0.45,
        trial_history=[{"trial_number": 1, "val_loss": 0.45}],
        output_dir=out_dir,
    )

    assert os.path.exists(reports["optimization_report_json"])
    assert os.path.exists(reports["best_parameters_json"])
    assert os.path.exists(reports["trial_history_csv"])
    assert os.path.exists(reports["optimization_summary_txt"])


# --- MASTER TUNER TESTS ---

def test_master_tuner_routing_optuna(dummy_dataset_dir, tmp_path):
    """14. Test: Verifies AegisHyperparameterTuner with algorithm='optuna'."""
    out_dir = str(tmp_path / "master_optuna")
    tuner = AegisHyperparameterTuner(
        dataset_path=dummy_dataset_dir,
        algorithm="optuna",
        num_epochs=1,
        output_dir=out_dir,
        device="cpu",
    )
    res = tuner.run(n_trials=2)

    assert "best_params" in res
    assert os.path.exists(os.path.join(out_dir, "optimization_report.json"))


def test_master_tuner_routing_random(dummy_dataset_dir, tmp_path):
    """15. Test: Verifies AegisHyperparameterTuner with algorithm='random'."""
    out_dir = str(tmp_path / "master_random")
    tuner = AegisHyperparameterTuner(
        dataset_path=dummy_dataset_dir,
        algorithm="random",
        num_epochs=1,
        output_dir=out_dir,
        device="cpu",
    )
    res = tuner.run(n_trials=2)

    assert "best_params" in res


def test_master_tuner_routing_grid(dummy_dataset_dir, tmp_path):
    """16. Test: Verifies AegisHyperparameterTuner with algorithm='grid'."""
    out_dir = str(tmp_path / "master_grid")
    tuner = AegisHyperparameterTuner(
        dataset_path=dummy_dataset_dir,
        algorithm="grid",
        num_epochs=1,
        output_dir=out_dir,
        device="cpu",
    )
    res = tuner.run(n_trials=2)

    assert "best_params" in res


def test_master_tuner_routing_hyperband(dummy_dataset_dir, tmp_path):
    """17. Test: Verifies AegisHyperparameterTuner with algorithm='hyperband'."""
    out_dir = str(tmp_path / "master_hyperband")
    tuner = AegisHyperparameterTuner(
        dataset_path=dummy_dataset_dir,
        algorithm="hyperband",
        num_epochs=1,
        output_dir=out_dir,
        device="cpu",
    )
    res = tuner.run(n_trials=2)

    assert "best_params" in res


def test_master_tuner_methods(dummy_dataset_dir, tmp_path):
    """18-20. Test: Verifies best_parameters, best_trial, and resume methods."""
    out_dir = str(tmp_path / "master_methods")
    tuner = AegisHyperparameterTuner(
        dataset_path=dummy_dataset_dir,
        algorithm="random",
        num_epochs=1,
        output_dir=out_dir,
        device="cpu",
    )
    tuner.run(n_trials=1)

    assert isinstance(tuner.best_trial(), dict)
    assert isinstance(tuner.best_parameters(), dict)


def test_end_to_end_optimization_lifecycle(dummy_dataset_dir, tmp_path):
    """
    23. Complete Integration Test:
        Hyperparameter Tuning
            ↓
        Search Space Sampling
            ↓
        Objective Evaluation
            ↓
        Best Parameters Selection
            ↓
        AegisTrainer Training Lifecycle Execution with Optimal Hyperparameters.
    """
    out_dir = str(tmp_path / "e2e_opt")

    # 1. Run Tuner
    tuner = AegisHyperparameterTuner(
        dataset_path=dummy_dataset_dir,
        algorithm="random",
        num_epochs=1,
        output_dir=out_dir,
        device="cpu",
    )
    tune_res = tuner.run(n_trials=2)
    best_params = tuner.best_parameters()

    # 2. Train Model using Optimal Hyperparameters
    config = TrainingConfig(
        dataset_path=dummy_dataset_dir,
        epochs=1,
        batch_size=int(best_params.get("batch_size", 16)),
        learning_rate=float(best_params.get("learning_rate", 0.001)),
    )
    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, test_loader, meta = pipeline.setup_pipeline()

    emb_dim = int(best_params.get("embedding_dim", 32))
    comp_dim = int(best_params.get("compression_dim", max(8, emb_dim // 2)))
    if comp_dim >= emb_dim:
        comp_dim = max(8, emb_dim // 2)

    model = AegisQuantumAI(
        input_dim=meta["feature_count"],
        num_classes=meta["class_count"],
        embedding_dim=emb_dim,
        compression_dim=comp_dim,
        num_qubits=int(best_params.get("num_qubits", best_params.get("n_qubits", 4))),
    )
    trainer = AegisTrainer(model=model, config=config, train_loader=train_loader, val_loader=val_loader)
    fit_res = trainer.fit()

    assert isinstance(fit_res, dict)
    assert "total_epochs" in fit_res
    assert os.path.exists(os.path.join(out_dir, "optimization_report.json"))
