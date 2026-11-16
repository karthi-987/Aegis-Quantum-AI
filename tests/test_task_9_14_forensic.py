"""
Pytest Unit Test Suite for Task 9.14 — Final 1.0000 Performance Forensic Investigation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "experiments" / "task_9_14_final_forensic"


def test_directory_and_hashes():
    assert BASE_DIR.exists(), "experiments/task_9_14_final_forensic/ must exist."
    hash_file = BASE_DIR / "artifacts_hashes.json"
    assert hash_file.exists(), "artifacts_hashes.json must exist."

    with open(hash_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "aegis_checkpoint" in data
    assert "aegis_predictions" in data


def test_independent_prediction_files():
    aegis_csv = BASE_DIR / "independent_aegis_predictions.csv"
    tf_csv = BASE_DIR / "independent_transformer_predictions.csv"

    assert aegis_csv.exists(), "independent_aegis_predictions.csv must exist."
    assert tf_csv.exists(), "independent_transformer_predictions.csv must exist."

    df_aegis = pd.read_csv(aegis_csv)
    df_tf = pd.read_csv(tf_csv)

    assert len(df_aegis) == 37792, "Independent Aegis predictions must have 37,792 rows."
    assert len(df_tf) == 37792, "Independent Transformer predictions must have 37,792 rows."


def test_independent_metric_recomputation():
    metrics_file = BASE_DIR / "independent_metrics_recomputation.json"
    assert metrics_file.exists(), "independent_metrics_recomputation.json must exist."

    with open(metrics_file, "r", encoding="utf-8") as f:
        m = json.load(f)

    assert m["independent_aegis_metrics"]["Accuracy"] == 1.0
    assert m["independent_aegis_metrics"]["Macro F1"] == 1.0
    assert m["independent_transformer_metrics"]["Accuracy"] == 1.0


def test_identity_and_dataset_audits():
    aegis_id = BASE_DIR / "aegis_prediction_identity.json"
    ds_audit = BASE_DIR / "test_dataset_identity_audit.json"

    assert aegis_id.exists(), "aegis_prediction_identity.json must exist."
    assert ds_audit.exists(), "test_dataset_identity_audit.json must exist."

    with open(aegis_id, "r", encoding="utf-8") as f:
        aid = json.load(f)
    with open(ds_audit, "r", encoding="utf-8") as f:
        dsa = json.load(f)

    assert aid["prediction_identity_match"] is True
    assert dsa["test_sample_count"] == 37792


def test_checkpoint_and_evaluator_audits():
    ckpt_file = BASE_DIR / "checkpoint_forensics.json"
    eval_file = BASE_DIR / "minimal_evaluator_output.json"

    assert ckpt_file.exists(), "checkpoint_forensics.json must exist."
    assert eval_file.exists(), "minimal_evaluator_output.json must exist."

    with open(ckpt_file, "r", encoding="utf-8") as f:
        ck = json.load(f)
    with open(eval_file, "r", encoding="utf-8") as f:
        ev = json.load(f)

    assert ck["nan_or_inf_detected"] is False
    assert ev["manual_aegis_accuracy"] == 1.0


def test_final_forensic_report():
    report_file = BASE_DIR / "FINAL_1_0000_FORENSIC_REPORT.md"
    assert report_file.exists(), "FINAL_1_0000_FORENSIC_REPORT.md must exist."

    content = report_file.read_text(encoding="utf-8")
    assert "TASK 9.14 — FINAL 1.0000 FORENSIC INVESTIGATION" in content
    assert "CONFIRMED_LEGITIMATE_IMPROVEMENT" in content
    assert "SCIENTIFIC VERDICT:" in content
