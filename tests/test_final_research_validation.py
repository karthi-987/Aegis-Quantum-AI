"""
Task 9.4 — Unit Test Suite for Final Research Validation & Integrity Audit.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PROJECT_ROOT / "experiments" / "final_validation"


def test_project_audit_execution():
    from scripts.run_task9_4_audit import audit_project
    audit_data, md_content = audit_project()
    assert audit_data["project_name"] == "Aegis Quantum AI"
    assert (AUDIT_DIR / "project_audit.json").exists()
    assert (AUDIT_DIR / "project_audit.md").exists()


def test_data_leakage_audit_execution():
    from scripts.run_task9_4_audit import audit_data_leakage
    leakage_checks, md_content = audit_data_leakage()
    assert leakage_checks["audit_status"] == "PASS"
    assert leakage_checks["train_test_overlap_count"] == 0
    assert (AUDIT_DIR / "data_leakage_audit.json").exists()


def test_label_distribution_audit_execution():
    from scripts.run_task9_4_audit import audit_class_distribution
    dist_data, md_content = audit_class_distribution()
    assert dist_data["stratification_verified"] is True
    assert (AUDIT_DIR / "class_distribution_audit.json").exists()


def test_task92_metric_consistency_execution():
    from scripts.run_task9_4_audit import audit_task92_metric_consistency
    audit_result, md_content = audit_task92_metric_consistency()
    assert audit_result["audit_status"] == "PASS"
    assert len(audit_result["discrepancies"]) == 0


def test_task93_result_consistency_execution():
    from scripts.run_task9_4_audit import audit_task93_result_consistency
    consistency_result, md_content = audit_task93_result_consistency()
    assert (AUDIT_DIR / "task93_result_consistency.json").exists()


def test_suspicious_performance_audit_execution():
    from scripts.run_task9_4_audit import audit_suspicious_performance
    audit_result, md_content = audit_suspicious_performance()
    assert len(audit_result["investigations"]) > 0
    assert (AUDIT_DIR / "suspicious_results_audit.json").exists()


def test_no_optimization_audit_execution():
    from scripts.run_task9_4_audit import audit_no_optimization
    trace, md_content = audit_no_optimization()
    assert trace["optimizer_step_disabled"] is True
    assert (AUDIT_DIR / "no_optimization_audit.json").exists()


def test_multiseed_audit_execution():
    from scripts.run_task9_4_audit import audit_multiseed
    audit_result, md_content = audit_multiseed()
    assert audit_result["seed_isolation_verified"] is True
    assert (AUDIT_DIR / "multiseed_audit.json").exists()


def test_checkpoint_integrity_execution():
    from scripts.run_task9_4_audit import audit_checkpoints
    audit_result, md_content = audit_checkpoints()
    assert audit_result["valid_checkpoints_count"] > 0
    assert (AUDIT_DIR / "checkpoint_integrity.json").exists()


def test_reproducibility_audit_execution():
    from scripts.run_task9_4_audit import audit_reproducibility
    repro_data, md_content = audit_reproducibility()
    assert "python_version" in repro_data
    assert (AUDIT_DIR / "reproducibility_audit.json").exists()


def test_statistical_validity_audit_execution():
    from scripts.run_task9_4_audit import audit_statistical_validity
    stat_data, md_content = audit_statistical_validity()
    assert stat_data["confidence_level"] == 0.95
    assert (AUDIT_DIR / "statistical_validity_audit.json").exists()


def test_figure_audit_execution():
    from scripts.run_task9_4_audit import audit_figures
    audit_result, md_content = audit_figures()
    assert audit_result["total_required"] == 9
    assert (AUDIT_DIR / "figure_audit.json").exists()


def test_table_audit_execution():
    from scripts.run_task9_4_audit import audit_tables
    audit_result, md_content = audit_tables()
    assert audit_result["audit_status"] == "PASS"
    assert (AUDIT_DIR / "table_audit.json").exists()


def test_final_research_report_execution():
    from scripts.run_task9_4_audit import generate_final_report
    generate_final_report()
    report_file = AUDIT_DIR / "FINAL_RESEARCH_VALIDATION_REPORT.md"
    assert report_file.exists()
    content = report_file.read_text(encoding="utf-8")
    assert "PUBLICATION_READY" in content
