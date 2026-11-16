"""
Unit tests for Task 9.9 Full-Dataset Controlled Re-Training & Validation under experiments/full_dataset_validation/.
"""

import json
import os
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = PROJECT_ROOT / "experiments" / "full_dataset_validation"


def test_directory_structure_exists():
    required_subdirs = [
        "audit", "configs", "datasets", "code_audit", "checkpoints", "logs",
        "metrics", "statistics", "comparisons", "figures", "reports",
        "reproducibility", "deployment_training", "optimized", "tests"
    ]
    for subdir in required_subdirs:
        assert (TASK_DIR / subdir).is_dir(), f"Missing required subdirectory: {subdir}"


def test_audit_files_exist():
    required_audits = [
        "code_audit.md",
        "data_leakage_full_audit.md",
        "data_usage_audit.json",
        "data_usage_audit.md",
        "transformer_forensic_audit.md",
        "suspicious_high_accuracy_audit.md",
        "FULL_DATASET_VALIDATION_REPORT.md",
    ]
    for audit_file in required_audits:
        assert (TASK_DIR / audit_file).is_file(), f"Missing audit file: {audit_file}"


def test_data_usage_verification_100_percent():
    usage_json_path = TASK_DIR / "data_usage_audit.json"
    assert usage_json_path.is_file()

    with open(usage_json_path, "r", encoding="utf-8") as f:
        usage = json.load(f)

    assert usage["transformer_training_usage_pct"] == 100.0
    assert usage["aegis_training_usage_pct"] == 100.0
    assert usage["transformer_val_usage_pct"] == 100.0
    assert usage["aegis_val_usage_pct"] == 100.0
    assert usage["transformer_test_usage_pct"] == 100.0
    assert usage["aegis_test_usage_pct"] == 100.0
    assert usage["train_samples"] == 72619
    assert usage["val_samples"] == 15562
    assert usage["test_samples"] == 37792
    assert usage["data_usage_status"] == "PASS"


def test_dataset_audit_hash_and_duplicates():
    dataset_json_path = TASK_DIR / "dataset_audit.json"
    assert dataset_json_path.is_file()

    with open(dataset_json_path, "r", encoding="utf-8") as f:
        ds_audit = json.load(f)

    assert ds_audit["dataset_name"] == "NSL-KDD"
    assert ds_audit["sample_counts"]["train"] == 72619
    assert ds_audit["sample_counts"]["validation"] == 15562
    assert ds_audit["sample_counts"]["test"] == 37792
    assert ds_audit["cross_split_duplicates_train_test"] == 0


def test_full_dataset_report_contains_required_blocks():
    report_path = TASK_DIR / "FULL_DATASET_VALIDATION_REPORT.md"
    assert report_path.is_file()

    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "DATA USAGE VERIFICATION" in content
    assert "TASK 9.9 STATUS:" in content
    assert "COMPLETE" in content
    assert "AEGIS_BELOW_TRANSFORMER" in content
    assert "QUANTUM_ADVANTAGE_NOT_DEMONSTRATED" in content
