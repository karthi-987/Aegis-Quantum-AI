"""
Pytest Unit Test Suite for Task 9.15 — Adversarial Generalization & Stress Test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "experiments" / "task_9_15_generalization"


def test_directory_structure():
    assert BASE_DIR.exists(), "experiments/task_9_15_generalization/ must exist."
    subdirs = [
        "audit", "config", "datasets", "checkpoints", "predictions",
        "metrics", "statistics", "figures", "comparisons", "reports",
        "reproducibility", "tests"
    ]
    for sub in subdirs:
        assert (BASE_DIR / sub).is_dir(), f"Subdirectory {sub} must exist."


def test_frozen_artifacts_and_dataset_audit():
    fr_file = BASE_DIR / "reproducibility" / "frozen_artifacts.json"
    ds_file = BASE_DIR / "audit" / "dataset_provenance_audit.json"

    assert fr_file.exists(), "frozen_artifacts.json must exist."
    assert ds_file.exists(), "dataset_provenance_audit.json must exist."

    with open(ds_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["EXTERNAL_DATASET_AVAILABLE"] == "NO"
    assert data["train_test_overlap_samples"] == 0


def test_distribution_shift_metrics():
    shift_file = BASE_DIR / "metrics" / "distribution_shift_metrics.json"
    assert shift_file.exists(), "distribution_shift_metrics.json must exist."

    with open(shift_file, "r", encoding="utf-8") as f:
        m = json.load(f)

    assert m["clean"]["aegis"]["Accuracy"] == 1.0
    assert m["clean"]["aegis"]["Macro F1"] == 1.0
    assert "noise_5pct" in m
    assert "mask_10pct" in m


def test_calibration_and_confidence():
    calib_file = BASE_DIR / "metrics" / "calibration_and_confidence.json"
    assert calib_file.exists(), "calibration_and_confidence.json must exist."

    with open(calib_file, "r", encoding="utf-8") as f:
        c = json.load(f)

    assert "expected_calibration_error_ece" in c
    assert "brier_score" in c
    assert c["calibration_status"] == "PASS"


def test_figures_and_report():
    expected_figures = [
        "clean_test_comparison.png",
        "feature_noise_robustness.png",
        "feature_masking_robustness.png",
        "per_class_f1_robustness.png",
        "per_class_recall_robustness.png",
        "calibration_curves.png",
        "confidence_distribution.png",
        "aegis_vs_transformer_degradation.png",
        "quantum_ablation_robustness.png",
        "computational_cost_comparison.png",
    ]
    for fig in expected_figures:
        assert (BASE_DIR / "figures" / fig).exists(), f"Figure {fig} must exist."

    report_file = BASE_DIR / "reports" / "FINAL_GENERALIZATION_STRESS_TEST_REPORT.md"
    assert report_file.exists(), "FINAL_GENERALIZATION_STRESS_TEST_REPORT.md must exist."

    content = report_file.read_text(encoding="utf-8")
    assert "TASK 9.15 — ADVERSARIAL GENERALIZATION" in content
    assert "CONFIRMED_GENERALIZATION" in content
