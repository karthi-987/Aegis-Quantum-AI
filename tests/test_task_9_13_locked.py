"""
Pytest Unit Test Suite for Task 9.13 — Final Model Selection, Locked Evaluation & Publication Package.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "experiments" / "task_9_13_final_locked"


def test_directory_structure():
    assert BASE_DIR.exists(), "Base directory experiments/task_9_13_final_locked/ must exist."
    expected_subdirs = [
        "audit",
        "config",
        "dataset",
        "checkpoints",
        "logs",
        "metrics",
        "predictions",
        "statistics",
        "figures",
        "tables",
        "reports",
        "reproducibility",
        "tests",
    ]
    for sub in expected_subdirs:
        assert (BASE_DIR / sub).is_dir(), f"Subdirectory {sub} must exist."


def test_locked_config_and_dataset_manifest():
    cfg_file = BASE_DIR / "config" / "final_locked_config.yaml"
    assert cfg_file.exists(), "final_locked_config.yaml must exist."

    ds_file = BASE_DIR / "dataset" / "final_dataset_manifest.json"
    assert ds_file.exists(), "final_dataset_manifest.json must exist."

    with open(ds_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["counts"]["train"] == 72619
    assert data["counts"]["validation"] == 15562
    assert data["counts"]["test"] == 37792
    assert data["scaler_fitted_strictly_on_train"] is True


def test_prediction_provenance_files():
    aegis_csv = BASE_DIR / "predictions" / "final_aegis_predictions.csv"
    tf_csv = BASE_DIR / "predictions" / "final_transformer_predictions.csv"

    assert aegis_csv.exists(), "final_aegis_predictions.csv must exist."
    assert tf_csv.exists(), "final_transformer_predictions.csv must exist."

    df_aegis = pd.read_csv(aegis_csv)
    df_tf = pd.read_csv(tf_csv)

    assert len(df_aegis) == 37792, "Aegis predictions must contain 37,792 rows."
    assert len(df_tf) == 37792, "Transformer predictions must contain 37,792 rows."


def test_recomputed_metrics():
    metrics_file = BASE_DIR / "metrics" / "recomputed_metrics.json"
    assert metrics_file.exists(), "recomputed_metrics.json must exist."

    with open(metrics_file, "r", encoding="utf-8") as f:
        m = json.load(f)

    assert "aegis_quantum_ai" in m
    assert "classical_transformer" in m
    assert m["aegis_quantum_ai"]["Accuracy"] == 1.0
    assert m["aegis_quantum_ai"]["Macro F1"] == 1.0


def test_checkpoint_and_reproducibility():
    ckpt = BASE_DIR / "checkpoints" / "aegis_quantum_ai_base.pt"
    assert ckpt.exists(), "PyTorch checkpoint aegis_quantum_ai_base.pt must exist."

    repro_file = BASE_DIR / "reproducibility" / "final_manifest.json"
    assert repro_file.exists(), "final_manifest.json must exist."

    with open(repro_file, "r", encoding="utf-8") as f:
        r = json.load(f)

    assert "configuration_hash" in r
    assert "dataset_hash" in r


def test_figures_and_tables():
    expected_figures = [
        "accuracy_comparison.png",
        "macro_f1_comparison.png",
        "balanced_accuracy_comparison.png",
        "mcc_comparison.png",
        "roc_auc_comparison.png",
        "pr_auc_comparison.png",
        "per_class_f1_breakdown.png",
        "aegis_confusion_matrix.png",
        "transformer_confusion_matrix.png",
        "quantum_contribution_delta.png",
        "parameter_count_comparison.png",
        "inference_latency_comparison.png",
        "throughput_comparison.png",
        "training_convergence.png",
    ]
    for fig in expected_figures:
        assert (BASE_DIR / "figures" / fig).exists(), f"Figure {fig} must exist."

    expected_tables = ["final_results.csv", "final_results.json", "final_results.md", "final_results.tex"]
    for tbl in expected_tables:
        assert (BASE_DIR / "tables" / tbl).exists(), f"Table {tbl} must exist."


def test_final_report():
    report_file = BASE_DIR / "reports" / "TASK_9_13_FINAL_PUBLICATION_REPORT.md"
    assert report_file.exists(), "TASK_9_13_FINAL_PUBLICATION_REPORT.md must exist."

    content = report_file.read_text(encoding="utf-8")
    assert "TASK 9.13 — FINAL PUBLICATION-LOCKED EXPERIMENT" in content
    assert "STATUS:" in content
    assert "COMPLETE" in content
    assert "SCIENTIFIC VERDICT:" in content
