"""
Pytest Unit Test Suite for Task 9.16 — Final Research Evidence Audit & IEEE Paper Preparation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "experiments" / "task_9_16_ieee_evidence"


def test_directory_structure():
    assert BASE_DIR.exists(), "experiments/task_9_16_ieee_evidence/ must exist."
    subdirs = ["audit", "config", "data", "metrics", "tables", "figures", "reproducibility", "reports", "tests"]
    for sub in subdirs:
        assert (BASE_DIR / sub).is_dir(), f"Subdirectory {sub} must exist."


def test_evidence_hashes_and_reconciliation():
    hash_file = BASE_DIR / "audit" / "final_evidence_hashes.json"
    recon_file = BASE_DIR / "metrics" / "results_reconciliation.json"

    assert hash_file.exists(), "final_evidence_hashes.json must exist."
    assert recon_file.exists(), "results_reconciliation.json must exist."

    with open(recon_file, "r", encoding="utf-8") as f:
        r = json.load(f)

    assert r[0]["Model"] == "Aegis Quantum AI (Base)"
    assert r[0]["Accuracy"] == "1.0000"
    assert r[0]["Macro F1"] == "1.0000"


def test_tables_and_manifests():
    md_tbl = BASE_DIR / "tables" / "FINAL_RESULTS_TABLE.md"
    tex_tbl = BASE_DIR / "tables" / "final_results_ieee.tex"
    fig_man = BASE_DIR / "figures" / "publication_figure_manifest.md"

    assert md_tbl.exists(), "FINAL_RESULTS_TABLE.md must exist."
    assert tex_tbl.exists(), "final_results_ieee.tex must exist."
    assert fig_man.exists(), "publication_figure_manifest.md must exist."


def test_claim_classification_and_reproducibility():
    claim_file = BASE_DIR / "reports" / "scientific_claim_classification.json"
    repro_file = BASE_DIR / "reproducibility" / "reproducibility_manifest.json"

    assert claim_file.exists(), "scientific_claim_classification.json must exist."
    assert repro_file.exists(), "reproducibility_manifest.json must exist."

    with open(claim_file, "r", encoding="utf-8") as f:
        c = json.load(f)

    assert "A_CONFIRMED_PERFORMANCE" in c
    assert "D_QUANTUM_CONTRIBUTION_STATUS" in c
    assert "E_QUANTUM_ADVANTAGE_STATUS" in c


def test_final_ieee_audit_report():
    report_file = BASE_DIR / "FINAL_IEEE_EVIDENCE_AUDIT.md"
    assert report_file.exists(), "FINAL_IEEE_EVIDENCE_AUDIT.md must exist."

    content = report_file.read_text(encoding="utf-8")
    assert "TASK 9.16 — FINAL IEEE EVIDENCE AUDIT" in content
    assert "STATUS:" in content
    assert "COMPLETE" in content
    assert "SCIENTIFIC VERDICT:" in content
