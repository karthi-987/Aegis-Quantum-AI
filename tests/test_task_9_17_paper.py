"""
Pytest Unit Test Suite for Task 9.17 — Write the Complete IEEE Research Paper.
"""

from __future__ import annotations

import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"


def test_paper_directory_structure():
    assert PAPER_DIR.exists(), "paper/ directory must exist."
    assert (PAPER_DIR / "figures").is_dir(), "paper/figures/ must exist."
    assert (PAPER_DIR / "tables").is_dir(), "paper/tables/ must exist."
    assert (PAPER_DIR / "references").is_dir(), "paper/references/ must exist."


def test_paper_manuscript_files():
    md_file = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.md"
    tex_file = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.tex"

    assert md_file.exists(), "AEGIS_QUANTUM_AI_IEEE_PAPER.md must exist."
    assert tex_file.exists(), "AEGIS_QUANTUM_AI_IEEE_PAPER.tex must exist."

    md_text = md_file.read_text(encoding="utf-8")
    tex_text = tex_file.read_text(encoding="utf-8")

    assert "Aegis Quantum AI" in md_text
    assert "1.0000 Accuracy" in md_text
    assert "\\documentclass[conference]{IEEEtran}" in tex_text


def test_references_and_claims():
    ref_file = PAPER_DIR / "references" / "REFERENCES_TO_VERIFY.md"
    audit_file = PAPER_DIR / "CLAIM_AUDIT.md"
    trace_file = PAPER_DIR / "PAPER_EVIDENCE_TRACEABILITY.md"

    assert ref_file.exists(), "REFERENCES_TO_VERIFY.md must exist."
    assert audit_file.exists(), "CLAIM_AUDIT.md must exist."
    assert trace_file.exists(), "PAPER_EVIDENCE_TRACEABILITY.md must exist."

    ref_text = ref_file.read_text(encoding="utf-8")
    assert "[REF-01]" in ref_text
    assert "[REF-10]" in ref_text


def test_scientific_disclosures():
    md_file = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.md"
    md_text = md_file.read_text(encoding="utf-8")

    assert "quantum advantage over the classical Transformer baseline is not demonstrated" in md_text
    assert "EXTERNAL_DATASET_AVAILABLE" in md_text or "external dataset was available" in md_text
    assert "+21.14% Macro F1" in md_text
