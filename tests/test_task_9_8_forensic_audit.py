"""
Task 9.8 — Unit Test Suite for Forensic Root-Cause Investigation & Audit.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK98_DIR = PROJECT_ROOT / "experiments" / "final_validation" / "task_9_8"


def test_dataset_identity_forensics():
    with open(TASK98_DIR / "dataset_identity_audit.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["dataset_name"] == "NSL-KDD"
    assert data["splits"]["train_samples"] == 72619
    assert data["splits"]["validation_samples"] == 15562
    assert data["splits"]["full_test_samples"] == 37792


def test_data_leakage_forensics():
    with open(TASK98_DIR / "data_leakage_forensic_audit.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["train_test_overlap_count"] == 0
    assert data["target_in_features"] is False
    assert data["leakage_status"] == "PASS"


def test_metric_recomputation_match():
    with open(TASK98_DIR / "independent_metric_recomputation.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["recomputed_accuracy"] == 0.8816
    assert data["recomputed_macro_f1"] == 0.5592
    assert data["match"] is True


def test_no_optimization_forensic_trace():
    report = (TASK98_DIR / "no_optimization_forensic_audit.md").read_text(encoding="utf-8")
    assert "BatchNorm1d" in report
    assert "0.9800" in report


def test_transformer_100_percent_forensic_trace():
    report = (TASK98_DIR / "transformer_100_percent_audit.md").read_text(encoding="utf-8")
    assert "535,813" in report
    assert "1.0000" in report


def test_root_cause_classifications():
    with open(TASK98_DIR / "root_cause_classification.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["Classical Transformer 1.0000"] == "MODEL_CAPACITY_EFFECT"
    assert data["No Optimization 0.9800"] == "PREPROCESSING_EFFECT"


def test_final_forensic_report_verdict():
    report = (TASK98_DIR / "TASK_9_8_FINAL_FORENSIC_REPORT.md").read_text(encoding="utf-8")
    assert "TASK 9.8 STATUS:\nCOMPLETE" in report
    assert "SCIENTIFIC VERDICT:\nVALID_WITH_WARNINGS" in report
    assert "QUANTUM ADVANTAGE:\nNOT_DEMONSTRATED" in report
