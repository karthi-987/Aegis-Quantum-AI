"""
Pytest Unit Test Suite for Task 9.18 — IEEE Literature Verification & Final Paper Audit.
"""

from __future__ import annotations

import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"


def test_references_and_bibtex():
    bib_file = PAPER_DIR / "references" / "REFERENCES.bib"
    ver_file = PAPER_DIR / "references" / "VERIFIED_REFERENCES.md"

    assert bib_file.exists(), "REFERENCES.bib must exist."
    assert ver_file.exists(), "VERIFIED_REFERENCES.md must exist."

    bib_text = bib_file.read_text(encoding="utf-8")
    assert "tavallaee2009detailed" in bib_text
    assert "havlicek2019supervised" in bib_text
    assert "vaswani2017attention" in bib_text


def test_no_unreplaced_placeholders():
    md_file = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.md"
    tex_file = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.tex"

    md_text = md_file.read_text(encoding="utf-8")
    tex_text = tex_file.read_text(encoding="utf-8")

    assert "[REF-" not in md_text, "No [REF-] placeholders must remain in Markdown paper."
    assert "[REF-" not in tex_text, "No [REF-] placeholders must remain in LaTeX paper."


def test_scientific_disclosures():
    md_file = PAPER_DIR / "AEGIS_QUANTUM_AI_IEEE_PAPER.md"
    md_text = md_file.read_text(encoding="utf-8")

    assert "quantum advantage over classical self-attention is not demonstrated" in md_text
    assert "EXTERNAL_DATASET_AVAILABLE" in md_text or "external dataset was available" in md_text


def test_audits_and_checklists():
    fig_audit = PAPER_DIR / "FINAL_FIGURE_TABLE_AUDIT.md"
    quality_audit = PAPER_DIR / "FINAL_PAPER_QUALITY_AUDIT.md"
    checklist = PAPER_DIR / "IEEE_SUBMISSION_CHECKLIST.md"

    assert fig_audit.exists(), "FINAL_FIGURE_TABLE_AUDIT.md must exist."
    assert quality_audit.exists(), "FINAL_PAPER_QUALITY_AUDIT.md must exist."
    assert checklist.exists(), "IEEE_SUBMISSION_CHECKLIST.md must exist."
