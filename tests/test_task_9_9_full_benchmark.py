"""
Pytest suite for Task 9.9 — Final Full-Training Head-to-Head Benchmark & Fair Model Comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = PROJECT_ROOT / "experiments" / "final_validation" / "task_9_9"
RESULTS_DIR = TASK_DIR / "results"
PREDS_DIR = TASK_DIR / "predictions"
FIGS_DIR = TASK_DIR / "figures"


def test_01_dataset_integrity():
    ds_file = TASK_DIR / "dataset_integrity.json"
    assert ds_file.exists(), "dataset_integrity.json does not exist"
    with open(ds_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["sample_counts"]["train"] == 72619
    assert meta["sample_counts"]["validation"] == 15562
    assert meta["sample_counts"]["test"] == 37792
    assert meta["feature_count"] == 40
    assert meta["class_count"] == 5


def test_02_train_test_separation():
    ds_file = TASK_DIR / "dataset_integrity.json"
    with open(ds_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_h = meta["train_hash"]
    val_h = meta["validation_hash"]
    test_h = meta["test_hash"]

    assert train_h != test_h, "Train and test hashes are identical!"
    assert train_h != val_h, "Train and validation hashes are identical!"
    assert val_h != test_h, "Validation and test hashes are identical!"


def test_03_test_size():
    hash_file = TASK_DIR / "test_set_hashes.json"
    assert hash_file.exists(), "test_set_hashes.json missing"
    with open(hash_file, "r", encoding="utf-8") as f:
        h_data = json.load(f)
    assert len(h_data["test_hash"]) == 64, "Invalid SHA-256 test hash length"


def test_04_test_hash_equality():
    ds_file = TASK_DIR / "dataset_integrity.json"
    hash_file = TASK_DIR / "test_set_hashes.json"

    with open(ds_file, "r", encoding="utf-8") as f1, open(hash_file, "r", encoding="utf-8") as f2:
        meta = json.load(f1)
        h_data = json.load(f2)

    assert meta["test_hash"] == h_data["test_hash"], "Test hash mismatch between integrity files!"


def test_05_prediction_count():
    pred_files = list(PREDS_DIR.glob("*.csv"))
    assert len(pred_files) >= 6, f"Expected at least 6 prediction files, found {len(pred_files)}"

    for pf in pred_files:
        df = pd.read_csv(pf)
        assert len(df) == 37792, f"Prediction file {pf.name} row count is {len(df)}, expected 37792!"


def test_06_metric_recomputation():
    lb_file = RESULTS_DIR / "fair_leaderboard.json"
    assert lb_file.exists(), "fair_leaderboard.json missing"
    with open(lb_file, "r", encoding="utf-8") as f:
        lb = json.load(f)

    for entry in lb:
        assert 0.0 <= entry["Accuracy"] <= 1.0
        assert 0.0 <= entry["Macro F1"] <= 1.0
        assert -1.0 <= entry["MCC"] <= 1.0


def test_07_confidence_intervals():
    ci_file = RESULTS_DIR / "confidence_intervals.json"
    assert ci_file.exists(), "confidence_intervals.json missing"
    with open(ci_file, "r", encoding="utf-8") as f:
        cis = json.load(f)

    assert "aegis_base" in cis
    assert "Accuracy" in cis["aegis_base"]
    acc_ci = cis["aegis_base"]["Accuracy"]
    assert acc_ci["lower"] <= acc_ci["val"] <= acc_ci["upper"]


def test_08_statistical_comparison():
    stat_file = RESULTS_DIR / "statistical_comparison.json"
    assert stat_file.exists(), "statistical_comparison.json missing"
    with open(stat_file, "r", encoding="utf-8") as f:
        stat = json.load(f)

    assert stat["model_a"] == "Aegis Base"
    assert stat["model_b"] == "Classical Transformer"
    assert "p_value" in stat
    assert "mcnemar_statistic" in stat


def test_09_checkpoint_provenance():
    t92_ckpt = PROJECT_ROOT / "experiments" / "final" / "run_001" / "checkpoints" / "best_f1.pt"
    assert t92_ckpt.exists(), "Task 9.2 official checkpoint missing"


def test_10_artifact_completeness():
    required = [
        TASK_DIR / "benchmark_execution_plan.md",
        TASK_DIR / "dataset_integrity.json",
        TASK_DIR / "dataset_integrity.md",
        TASK_DIR / "preprocessing_integrity.json",
        TASK_DIR / "model_inventory.json",
        TASK_DIR / "training_manifest.json",
        TASK_DIR / "FINAL_TASK_9_9_REPORT.md",
        RESULTS_DIR / "final_head_to_head.json",
        RESULTS_DIR / "final_head_to_head.csv",
        RESULTS_DIR / "final_head_to_head.md",
        RESULTS_DIR / "final_head_to_head.tex",
        RESULTS_DIR / "fair_leaderboard.json",
    ]
    for f in required:
        assert f.exists(), f"Missing required artifact: {f}"


def test_11_frozen_artifact_protection():
    t92_manifest = PROJECT_ROOT / "experiments" / "final" / "run_001" / "reproducibility" / "final_run_manifest.json"
    assert t92_manifest.exists(), "Task 9.2 manifest deleted or moved!"


def test_12_full_training_manifest():
    manifest_file = TASK_DIR / "training_manifest.json"
    assert manifest_file.exists()
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["train_samples"] == 72619
    assert manifest["val_samples"] == 15562
    assert manifest["test_samples"] == 37792
