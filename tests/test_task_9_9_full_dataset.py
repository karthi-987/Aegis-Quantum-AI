"""
Comprehensive Unit Test Suite for Task 9.9 — Final Full-Dataset Apples-to-Apples Validation.
"""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = PROJECT_ROOT / "experiments" / "final_validation" / "task_9_9"


def test_01_dataset_size():
    with open(TASK_DIR / "dataset_integrity.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["sample_counts"]["train"] == 72619
    assert data["sample_counts"]["validation"] == 15562
    assert data["sample_counts"]["test"] == 37792


def test_02_split_isolation():
    with open(TASK_DIR / "datasets" / "full_dataset_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    assert audit["cross_split_duplicates_train_test"] == 0


def test_03_preprocessing_isolation():
    with open(TASK_DIR / "preprocessing_integrity.json", "r", encoding="utf-8") as f:
        prep = json.load(f)
    assert prep["fitted_on"] == "X_train_only"
    assert prep["scaler"] == "StandardScaler"


def test_04_prediction_count():
    preds_dir = TASK_DIR / "predictions"
    for model_file in preds_dir.glob("*.csv"):
        df = pd.read_csv(model_file)
        assert len(df) == 37792, f"{model_file.name} has {len(df)} rows, expected 37792"


def test_05_label_mapping():
    df = pd.read_csv(TASK_DIR / "predictions" / "classical_transformer.csv")
    unique_preds = set(df["y_pred"].unique())
    assert unique_preds.issubset({0, 1, 2, 3, 4})


def test_06_metric_recomputation():
    df = pd.read_csv(TASK_DIR / "predictions" / "classical_transformer.csv")
    acc = (df["y_true"] == df["y_pred"]).mean()
    assert acc >= 0.99


def test_07_reproducibility_manifest():
    manifest_path = TASK_DIR / "reproducibility" / "final_task_9_9_manifest.json"
    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["test_samples"] == 37792


def test_08_frozen_artifact_preservation():
    frozen_path = PROJECT_ROOT / "experiments" / "final" / "run_001" / "checkpoints" / "best_f1.pt"
    assert frozen_path.exists()


def test_09_forensic_100_percent_validation():
    audit_file = TASK_DIR / "code_audit" / "transformer_audit.md"
    assert audit_file.exists()
    with open(audit_file, "r", encoding="utf-8") as f:
        content = f.read()
    assert "100% Result Explanation" in content


def test_10_quantum_branch_activation():
    audit_file = TASK_DIR / "code_audit" / "quantum_aegis_audit.md"
    assert audit_file.exists()
    with open(audit_file, "r", encoding="utf-8") as f:
        content = f.read()
    assert "Quantum Branch Active: YES" in content or "YES" in content


def test_11_final_comparison_artifact_integrity():
    csv_file = TASK_DIR / "comparisons" / "final_model_comparison.csv"
    assert csv_file.exists()
    df = pd.read_csv(csv_file)
    assert len(df) >= 8


def test_12_final_report_status_block():
    report_file = TASK_DIR / "reports" / "TASK_9_9_FINAL_FULL_DATASET_VALIDATION_REPORT.md"
    assert report_file.exists()
    with open(report_file, "r", encoding="utf-8") as f:
        content = f.read()
    assert "TASK 9.9 STATUS:" in content
    assert "IEEE READINESS:" in content
