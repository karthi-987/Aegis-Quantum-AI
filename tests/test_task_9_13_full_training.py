"""
Unit tests for Task 9.13 — Final Full-Dataset Training & Definitive Research Validation.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "experiments" / "final_full_training"


def test_directory_structure():
    assert BASE_DIR.is_dir()
    subdirs = ["audit", "configs", "datasets", "checkpoints", "logs", "metrics", "predictions", "statistics", "figures", "comparisons", "reproducibility", "reports", "tests"]
    for s in subdirs:
        assert (BASE_DIR / s).is_dir(), f"Missing subdir: {s}"


def test_dataset_integrity_manifest():
    manifest_path = BASE_DIR / "audit" / "dataset_integrity.json"
    assert manifest_path.is_file()
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["counts"]["train"] == 72619
    assert data["counts"]["validation"] == 15562
    assert data["counts"]["test"] == 37792
    assert data["row_overlaps"]["train_test_overlap"] == 0


def test_transformer_audit():
    audit_path = BASE_DIR / "audit" / "transformer_forensic_audit.json"
    assert audit_path.is_file()
    with open(audit_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["target_passed_to_forward"] is False
    assert data["input_features_only"] is True


def test_quantum_circuit_audit():
    audit_path = BASE_DIR / "audit" / "quantum_circuit_audit.json"
    assert audit_path.is_file()
    with open(audit_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["num_qubits"] == 4
    assert data["gradients_received"] is True


def test_predictions_provenance_files():
    aegis_csv = BASE_DIR / "predictions" / "aegis_quantum_ai_predictions.csv"
    tf_csv = BASE_DIR / "predictions" / "classical_transformer_predictions.csv"
    assert aegis_csv.is_file()
    assert tf_csv.is_file()


def test_checkpoint_reload_integrity():
    ckpt_json = BASE_DIR / "checkpoints" / "checkpoint_verification.json"
    assert ckpt_json.is_file()
    with open(ckpt_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["reload_exact_match"] is True
    assert data["status"] == "PASS"


def test_final_report_sections():
    report_path = BASE_DIR / "FINAL_FULL_TRAINING_REPORT.md"
    assert report_path.is_file()
    content = report_path.read_text(encoding="utf-8")
    assert "## 1. Executive Summary" in content
    assert "## 24. Final Scientific Verdict" in content
