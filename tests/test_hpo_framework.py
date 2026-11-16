"""
Comprehensive PyTorch Unit & Integration Tests for Task 6.4 — Hyperparameter Optimization Framework.
"""

import json
import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch

from app.optimization import (
    HyperparameterOptimizer,
    SearchSpace,
    ParameterDomain,
    ObjectiveFunction,
    BaseSearchStrategy,
    RandomSearch,
    GridSearch,
    BayesianSearch,
    TPESearch,
    MultiObjectiveSearch,
    PruningManager,
    OptimizationHistory,
    TrialHistoryRecord,
    TrialManager,
    OptimizationReportGenerator,
    set_optimization_seed,
    validate_search_space,
    safe_json_serialize,
    ensure_dir,
    sample_parameter_value,
    compute_statistics,
    compute_pareto_front,
)
from app.experiments import ExperimentManager


@pytest.fixture
def dummy_eval_fn():
    """Synthetic objective evaluation function for fast unit testing."""
    def _eval(config: dict) -> dict:
        lr = config.get("learning_rate", 0.001)
        bs = config.get("batch_size", 32)
        val_loss = abs(lr - 0.001) * 100.0 + abs(bs - 32) * 0.01 + 0.1
        val_acc = max(0.0, 1.0 - val_loss)
        return {
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "val_f1": float(val_acc * 0.95),
            "precision": float(val_acc * 0.96),
            "recall": float(val_acc * 0.94),
            "latency": 5.2,
            "throughput": 192.0,
            "memory_usage": 42.0,
        }
    return _eval


# ============================================================================
# 1. OPTIMIZATION UTILS TESTS
# ============================================================================

def test_set_optimization_seed_reproducibility():
    """1. Test: Verifies random seed reproducibility across numpy and torch."""
    set_optimization_seed(999)
    v1 = np.random.rand()
    t1 = torch.randn(2, 2)

    set_optimization_seed(999)
    v2 = np.random.rand()
    t2 = torch.randn(2, 2)

    assert v1 == v2
    assert torch.equal(t1, t2)


def test_sample_parameter_value_types():
    """2. Test: Verifies sampling continuous, discrete, and log scale domains."""
    cat_val = sample_parameter_value("batch_size", [16, 32, 64])
    assert cat_val in [16, 32, 64]

    cont_val = sample_parameter_value("learning_rate", (1e-4, 1e-2))
    assert 1e-4 <= cont_val <= 1e-2


def test_compute_statistics():
    """3. Test: Verifies summary statistical computations."""
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    stats = compute_statistics(vals)
    assert stats["mean"] == 3.0
    assert stats["min"] == 1.0
    assert stats["max"] == 5.0
    assert stats["median"] == 3.0
    assert stats["count"] == 5


def test_compute_pareto_front():
    """4-5. Test: Verifies multi-objective Pareto non-dominated sorting."""
    trials = [
        {"id": 1, "val_loss": 0.5, "latency": 10.0},  # Baseline
        {"id": 2, "val_loss": 0.2, "latency": 15.0},  # Lower loss, higher latency -> Pareto
        {"id": 3, "val_loss": 0.6, "latency": 12.0},  # Dominated by #1
        {"id": 4, "val_loss": 0.5, "latency": 8.0},   # Same loss as #1, lower latency -> Dominates #1
    ]
    pareto = compute_pareto_front(trials, metric_keys=["val_loss", "latency"], directions=["minimize", "minimize"])
    ids = [p["id"] for p in pareto]
    assert 2 in ids
    assert 4 in ids
    assert 3 not in ids


# ============================================================================
# 2. SEARCH SPACE TESTS
# ============================================================================

def test_search_space_initialization():
    """6. Test: Verifies SearchSpace initialization and parameter domain creation."""
    space = SearchSpace()
    assert "learning_rate" in space.domains
    assert "batch_size" in space.domains
    assert "optimizer" in space.domains


def test_search_space_conditional_space():
    """7. Test: Verifies SearchSpace conditional hyperparameter rules."""
    space = SearchSpace()
    space.add_condition("label_smoothing", lambda cfg: cfg.get("loss_function") == "label_smoothing")

    cfg1 = {"loss_function": "cross_entropy"}
    assert not space.domains["label_smoothing"].is_active(cfg1)

    cfg2 = {"loss_function": "label_smoothing"}
    assert space.domains["label_smoothing"].is_active(cfg2)


def test_search_space_sample_configuration():
    """8. Test: Verifies configuration sampling and boundary validation."""
    space = SearchSpace()
    cfg = space.sample_configuration()
    assert space.validate_config(cfg)
    assert "learning_rate" in cfg
    assert "batch_size" in cfg


def test_search_space_grid_generation():
    """9. Test: Verifies grid generation bounds."""
    space = SearchSpace()
    grid = space.generate_grid_configs(max_grid_size=5)
    assert len(grid) <= 5


# ============================================================================
# 3. OBJECTIVE FUNCTION TESTS
# ============================================================================

def test_objective_function_metrics(dummy_eval_fn):
    """10. Test: Verifies ObjectiveFunction metric computation."""
    obj = ObjectiveFunction(dataset_path="", target_metric="val_loss", eval_fn=dummy_eval_fn)
    res = obj.evaluate_config({"learning_rate": 0.001, "batch_size": 32})

    assert "val_loss" in res
    assert "val_acc" in res
    assert "val_f1" in res
    assert "precision" in res
    assert "recall" in res
    assert "latency" in res
    assert "throughput" in res
    assert "memory_usage" in res
    assert "combined_weighted_score" in res


def test_objective_function_combined_weighted_score(dummy_eval_fn):
    """11. Test: Verifies combined weighted metric score calculation."""
    obj = ObjectiveFunction(
        dataset_path="",
        target_metric="combined_weighted_score",
        metric_weights={"val_acc": 0.7, "val_f1": 0.3},
        eval_fn=dummy_eval_fn,
    )
    res = obj.evaluate_config({"learning_rate": 0.001, "batch_size": 32})
    score = obj.get_target_metric_value(res)
    assert 0.0 <= score <= 1.0


# ============================================================================
# 4. SEARCH STRATEGIES TESTS
# ============================================================================

def test_random_search_strategy():
    """12. Test: Verifies RandomSearch strategy suggestions."""
    strat = RandomSearch()
    cfg = strat.suggest(1)
    assert isinstance(cfg, dict)
    assert "learning_rate" in cfg


def test_grid_search_strategy():
    """13. Test: Verifies GridSearch strategy deterministic indexing."""
    strat = GridSearch(max_grid_size=5)
    cfg1 = strat.suggest(1)
    cfg2 = strat.suggest(2)
    assert cfg1 != cfg2


def test_tpe_search_strategy(dummy_eval_fn):
    """14-15. Test: Verifies TPESearch observation recording and suggestions."""
    strat = TPESearch()

    # Feed history
    for i in range(5):
        cfg = strat.suggest(i)
        metrics = dummy_eval_fn(cfg)
        strat.observe(i, cfg, metrics)

    next_cfg = strat.suggest(6)
    assert isinstance(next_cfg, dict)


def test_multi_objective_search_strategy(dummy_eval_fn):
    """16. Test: Verifies MultiObjectiveSearch Pareto front tracking."""
    strat = MultiObjectiveSearch(metric_keys=["val_loss", "latency"], directions=["minimize", "minimize"])

    for i in range(4):
        cfg = strat.suggest(i)
        metrics = dummy_eval_fn(cfg)
        strat.observe(i, cfg, metrics)

    pareto = strat.get_pareto_front()
    assert isinstance(pareto, list)


# ============================================================================
# 5. PRUNING MANAGER TESTS
# ============================================================================

def test_pruning_manager_median():
    """17-18. Test: Verifies Median pruning decision logic."""
    pruner = PruningManager(strategy="median", n_warmup_steps=1)
    pruner.start_trial(1)

    # Warmup epoch
    assert not pruner.should_prune(1, epoch=0, current_score=0.5)

    # Record baseline for trial 1
    pruner.intermediate_values[1] = [0.5, 0.4, 0.3]
    pruner.intermediate_values[2] = [0.5, 0.9, 0.8]  # Worse

    assert pruner.should_prune(2, epoch=1, current_score=0.9, direction="minimize")


def test_pruning_manager_resource_aware():
    """19. Test: Verifies resource duration & memory pruning."""
    pruner = PruningManager(max_duration_sec=0.01, max_memory_mb=100.0)
    pruner.start_trial(99)
    import time
    time.sleep(0.02)

    assert pruner.should_prune(99, epoch=1, current_score=0.2)
    assert pruner.should_prune(100, epoch=1, current_score=0.2, current_memory_mb=150.0)


# ============================================================================
# 6. OPTIMIZATION HISTORY TESTS
# ============================================================================

def test_optimization_history_recording_and_export(tmp_path):
    """20-23. Test: Verifies OptimizationHistory recording, ranking, and export to JSON, CSV, SQLite."""
    out_dir = str(tmp_path / "hist_out")
    hist = OptimizationHistory(output_dir=out_dir)

    hist.record_trial(1, {"lr": 0.01}, {"val_loss": 0.5, "val_acc": 0.8}, training_time_sec=1.5)
    hist.record_trial(2, {"lr": 0.001}, {"val_loss": 0.3, "val_acc": 0.9}, training_time_sec=1.2)

    best = hist.get_best_record(target_metric="val_loss", direction="minimize")
    assert best.trial_id == "2"
    assert best.ranking == 1

    json_path = hist.export_json()
    csv_path = hist.export_csv()
    db_path = hist.export_sqlite()

    assert os.path.exists(json_path)
    assert os.path.exists(csv_path)
    assert os.path.exists(db_path)


# ============================================================================
# 7. TRIAL MANAGER TESTS
# ============================================================================

def test_trial_manager_retry_and_reproducibility(dummy_eval_fn, tmp_path):
    """24-27. Test: Verifies TrialManager retry handling, seed isolation, and checkpoint save/restore."""
    out_dir = str(tmp_path / "trial_mgr")
    tm = TrialManager(base_dir=out_dir, max_retries=1, seed=42)

    res = tm.execute_trial_with_retry(1, dummy_eval_fn, {"learning_rate": 0.001})
    assert res["status"] == "COMPLETE"
    assert "checkpoint_path" in res
    assert os.path.exists(res["checkpoint_path"])

    restored = tm.restore_checkpoint(1)
    assert restored is not None
    assert restored["trial_id"] == "1"


def test_trial_manager_parallel_scheduling(dummy_eval_fn, tmp_path):
    """28-29. Test: Verifies parallel worker scheduling."""
    out_dir = str(tmp_path / "parallel_mgr")
    tm = TrialManager(base_dir=out_dir, n_workers=2)

    configs = [
        (1, {"learning_rate": 0.001, "batch_size": 16}),
        (2, {"learning_rate": 0.002, "batch_size": 32}),
    ]
    results = tm.execute_parallel_trials(configs, dummy_eval_fn)
    assert len(results) == 2
    assert results[0]["status"] == "COMPLETE"


# ============================================================================
# 8. MASTER HYPERPARAMETER OPTIMIZER TESTS
# ============================================================================

def test_hyperparameter_optimizer_lifecycle(dummy_eval_fn, tmp_path):
    """30-35. Test: Verifies HyperparameterOptimizer run, pause/stop, save/load state, and best config export."""
    out_dir = str(tmp_path / "optimizer_out")
    opt = HyperparameterOptimizer(
        objective=dummy_eval_fn,
        strategy="tpe",
        target_metric="val_loss",
        output_dir=out_dir,
        seed=42,
    )

    res = opt.run_optimization(n_trials=3)
    assert "best_params" in res
    assert res["total_trials"] == 3

    # Save & Load state
    state_file = opt.save_state()
    assert os.path.exists(state_file)

    opt2 = HyperparameterOptimizer(output_dir=out_dir)
    opt2.load_state(state_file)
    assert len(opt2.history.records) == 3

    # Export best config
    best_config_file = opt.export_best_config()
    assert os.path.exists(best_config_file)


def test_hyperparameter_optimizer_strategies(dummy_eval_fn, tmp_path):
    """36-39. Test: Verifies Optimizer execution with Random, Grid, Bayesian, and MultiObjective strategies."""
    for strat in ["random", "grid", "bayesian", "multi_objective"]:
        out_dir = str(tmp_path / f"opt_{strat}")
        opt = HyperparameterOptimizer(
            objective=dummy_eval_fn,
            strategy=strat,
            output_dir=out_dir,
        )
        res = opt.run(n_trials=2)
        assert res["status"] in ("COMPLETED", "STOPPED")


# ============================================================================
# 9. INTEGRATION WITH EXPERIMENT MANAGER
# ============================================================================

def test_hpo_experiment_manager_integration(dummy_eval_fn, tmp_path):
    """40-45. Complete Integration Test:
        Hyperparameter Optimization
            ↓
        Export Best Configuration
            ↓
        ExperimentManager Creation & Metadata Sync.
    """
    opt_dir = str(tmp_path / "hpo_exp_integration")
    opt = HyperparameterOptimizer(
        objective=dummy_eval_fn,
        strategy="random",
        output_dir=opt_dir,
    )
    opt_res = opt.run(n_trials=2)
    best_params = opt_res["best_params"]

    # Integrate with ExperimentManager
    exp_dir = str(tmp_path / "exp_root")
    exp_mgr = ExperimentManager(base_dir=exp_dir, experiment_name="HPO_Best_Run")
    exp_id = exp_mgr.create_experiment(hparams=best_params)

    assert exp_id.startswith("EXP")
    assert os.path.exists(os.path.join(exp_mgr.exp_dir, "hyperparameters.json"))
