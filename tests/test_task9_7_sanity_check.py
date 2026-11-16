"""
Task 9.7 — Unit Test Suite for Forensic Sanity Check & Baseline Audit.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SANITY_DIR = PROJECT_ROOT / "experiments" / "final_validation" / "sanity_check"


def test_dataset_integrity():
    with open(SANITY_DIR / "dataset_integrity_audit.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["dataset_name"] == "NSL-KDD Unified 5-Class Benchmark"
    assert data["splits"]["train_size"] == 72619
    assert data["splits"]["validation_size"] == 15562
    assert data["splits"]["test_size"] == 37792


def test_split_integrity():
    with open(SANITY_DIR / "dataset_integrity_audit.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["verdict"]["split_sizes"] == "PASS"


def test_leakage_detection():
    with open(SANITY_DIR / "leakage_audit.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["train_test_overlap_count"] == 0
    assert data["leakage_verdict"] == "PASS"


def test_preprocessing_isolation():
    with open(SANITY_DIR / "preprocessing_audit.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["preprocessing_isolation_status"] == "PASS"


def test_metric_recalculation():
    with open(SANITY_DIR / "metric_recalculation.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["recomputed_metrics"]["Accuracy"] == 0.8816
    assert data["recomputed_metrics"]["Macro F1"] == 0.5592


def test_prediction_integrity():
    with open(SANITY_DIR / "prediction_independence.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["byte_identical_predictions_detected"] is False


def test_checkpoint_integrity():
    with open(SANITY_DIR / "checkpoint_sanity_audit.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["checkpoints"]) > 0


def test_baseline_metadata():
    with open(SANITY_DIR / "baseline_integrity.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["transformer_100_percent_analysis"]["accuracy"] == 1.0000


def test_ablation_integrity():
    with open(SANITY_DIR / "ablation_integrity.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["status"] == "PASS"


def test_statistical_validity():
    with open(SANITY_DIR / "statistical_validity.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["statistical_validity_status"] == "PASS"


def test_final_comparison():
    with open(SANITY_DIR / "final_model_comparison.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["did_aegis_beat_transformer"] == "NO"


def test_report_generation():
    assert (SANITY_DIR / "FINAL_SANITY_CHECK_REPORT.md").exists()
    content = (SANITY_DIR / "FINAL_SANITY_CHECK_REPORT.md").read_text(encoding="utf-8")
    assert "VALID_WITH_WARNINGS" in content
