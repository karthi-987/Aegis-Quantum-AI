"""
Unit tests for Task 9.10 Independent Validation & Forensic Audit under experiments/independent_validation/.
"""

import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PROJECT_ROOT / "experiments" / "independent_validation"


def test_audit_directory_exists():
    assert AUDIT_DIR.is_dir()


def test_required_audit_files_exist():
    required_files = [
        "project_execution_map.md",
        "dataset_reconstruction.json",
        "dataset_reconstruction.md",
        "class_mapping_audit.json",
        "class_mapping_audit.md",
        "data_leakage_forensic_audit.md",
        "preprocessing_audit.json",
        "preprocessing_audit.md",
        "transformer_predictions_independent.csv",
        "transformer_metric_recalculation.json",
        "transformer_metric_recalculation.md",
        "transformer_confusion_matrix.png",
        "transformer_per_class_metrics.json",
        "transformer_per_class_metrics.md",
        "transformer_prediction_identity.json",
        "aegis_large_predictions_independent.csv",
        "aegis_large_metric_recalculation.json",
        "aegis_large_metric_recalculation.md",
        "aegis_large_failure_analysis.md",
        "aegis_large_prediction_distribution.png",
        "aegis_large_confusion_matrix.png",
        "same_input_comparison.json",
        "prediction_agreement_matrix.png",
        "prediction_agreement.json",
        "test_contamination_audit.md",
        "training_pipeline_audit.md",
        "independent_statistical_sanity.json",
        "independent_statistical_sanity.md",
        "FINAL_INDEPENDENT_AUDIT_REPORT.md",
    ]
    for f_name in required_files:
        assert (AUDIT_DIR / f_name).is_file(), f"Missing required file: {f_name}"


def test_dataset_reconstruction_sizes():
    with open(AUDIT_DIR / "dataset_reconstruction.json", "r", encoding="utf-8") as f:
        ds = json.load(f)

    assert ds["dataset_name"] == "NSL-KDD"
    assert ds["train_samples"] == 72619
    assert ds["validation_samples"] == 15562
    assert ds["test_samples"] == 37792
    assert ds["feature_count"] == 40
    assert ds["class_count"] == 5


def test_class_mapping_consistency():
    with open(AUDIT_DIR / "class_mapping_audit.json", "r", encoding="utf-8") as f:
        cm = json.load(f)

    assert cm["class_mapping"]["0"] == "Normal"
    assert cm["class_mapping"]["1"] == "DoS"
    assert cm["class_mapping"]["2"] == "Probe"
    assert cm["class_mapping"]["3"] == "R2L"
    assert cm["class_mapping"]["4"] == "U2R"
    assert cm["mapping_audit_status"] == "PASS"


def test_transformer_metric_recalculation_100_percent():
    with open(AUDIT_DIR / "transformer_metric_recalculation.json", "r", encoding="utf-8") as f:
        m = json.load(f)

    assert m["Accuracy"] == 1.0
    assert m["Macro F1"] == 1.0


def test_transformer_prediction_identity():
    with open(AUDIT_DIR / "transformer_prediction_identity.json", "r", encoding="utf-8") as f:
        ident = json.load(f)

    assert ident["total_predictions"] == 37792
    assert ident["correct_predictions"] == 37792
    assert ident["incorrect_predictions"] == 0
    assert ident["np_array_equal_y_true_y_pred"] is True


def test_aegis_large_metric_recalculation_low_accuracy():
    with open(AUDIT_DIR / "aegis_large_metric_recalculation.json", "r", encoding="utf-8") as f:
        m = json.load(f)

    assert abs(m["Accuracy"] - 0.0280) < 0.001
    assert abs(m["Macro F1"] - 0.0269) < 0.001


def test_final_audit_report_summary_block():
    with open(AUDIT_DIR / "FINAL_INDEPENDENT_AUDIT_REPORT.md", "r", encoding="utf-8") as f:
        content = f.read()

    assert "TASK 9.10 — INDEPENDENT FINAL SANITY CHECK" in content
    assert "TASK 9.10 STATUS:\nCOMPLETE" in content
    assert "TRANSFORMER 100% RESULT:\nCONFIRMED" in content
    assert "AEGIS LARGE 2.8% RESULT:\nCONFIRMED" in content
    assert "SCIENTIFIC VERDICT:\nVALID" in content
