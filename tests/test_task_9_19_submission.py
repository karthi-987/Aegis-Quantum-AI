"""
Pytest Unit Test Suite for Task 9.19 — Final IEEE Submission Readiness.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"
SUB_DIR = PAPER_DIR / "final_submission"


def test_submission_directory_structure():
    assert SUB_DIR.exists(), "paper/final_submission/ must exist."
    assert (SUB_DIR / "figures").is_dir(), "paper/final_submission/figures/ must exist."
    assert (SUB_DIR / "tables").is_dir(), "paper/final_submission/tables/ must exist."


def test_submission_package_assets():
    tex_file = SUB_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.tex"
    pdf_file = SUB_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.pdf"
    bib_file = SUB_DIR / "REFERENCES.bib"
    hash_file = SUB_DIR / "FINAL_MANUSCRIPT_HASHES.json"

    assert tex_file.exists(), "AEGIS_QUANTUM_AI_IEEE_PAPER.tex must exist in final_submission."
    assert pdf_file.exists(), "AEGIS_QUANTUM_AI_IEEE_PAPER.pdf must exist in final_submission."
    assert bib_file.exists(), "REFERENCES.bib must exist in final_submission."
    assert hash_file.exists(), "FINAL_MANUSCRIPT_HASHES.json must exist in final_submission."

    with open(hash_file, "r", encoding="utf-8") as f:
        hashes = json.load(f)

    assert len(hashes) > 0, "FINAL_MANUSCRIPT_HASHES.json must contain hashed files."


def test_scientific_disclosures():
    tex_file = SUB_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.tex"
    tex_text = tex_file.read_text(encoding="utf-8")

    assert "quantum advantage over classical self-attention is not demonstrated" in tex_text or "not demonstrated" in tex_text
    assert "\\documentclass[conference]{IEEEtran}" in tex_text


def test_audit_reports():
    cite_rep = PAPER_DIR / "references" / "CITATION_VALIDATION_REPORT.md"
    claim_rep = PAPER_DIR / "FINAL_SCIENTIFIC_CLAIM_AUDIT.md"
    sub_rep = PAPER_DIR / "TASK_9_19_FINAL_SUBMISSION_REPORT.md"

    assert cite_rep.exists(), "CITATION_VALIDATION_REPORT.md must exist."
    assert claim_rep.exists(), "FINAL_SCIENTIFIC_CLAIM_AUDIT.md must exist."
    assert sub_rep.exists(), "TASK_9_19_FINAL_SUBMISSION_REPORT.md must exist."
