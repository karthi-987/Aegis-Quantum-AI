"""
Task 9.6 — Unit Test Suite for IEEE Research Paper Manuscript.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"


def test_manuscript_files_exist():
    assert (PAPER_DIR / "IEEE_PAPER.md").exists()
    assert (PAPER_DIR / "IEEE_PAPER.tex").exists()
    assert (PAPER_DIR / "IEEE_PAPER.md").stat().st_size > 500
    assert (PAPER_DIR / "IEEE_PAPER.tex").stat().st_size > 500


def test_section_files_exist():
    sections = [
        "abstract.md",
        "introduction.md",
        "related_work.md",
        "methodology.md",
        "experimental_setup.md",
        "results.md",
        "ablation_study.md",
        "statistical_analysis.md",
        "discussion.md",
        "limitations.md",
        "reproducibility.md",
        "conclusion.md",
        "references.bib",
    ]
    for s in sections:
        assert (PAPER_DIR / s).exists(), f"Missing section file: {s}"
        assert (PAPER_DIR / s).stat().st_size > 50


def test_figures_exist():
    figs = list((PAPER_DIR / "figures").glob("*.png"))
    assert len(figs) >= 9


def test_tables_exist():
    tabs = list((PAPER_DIR / "tables").glob("*.tex"))
    assert len(tabs) >= 6


def test_validation_artifacts():
    val_dir = PAPER_DIR / "validation"
    assert (val_dir / "claim_traceability.json").exists()
    assert (val_dir / "missing_citations.md").exists()
    assert (val_dir / "PAPER_QUALITY_REPORT.md").exists()


def test_numerical_consistency():
    from scripts.validate_ieee_paper import validate_ieee_paper_numerical_consistency
    assert validate_ieee_paper_numerical_consistency() is True


def test_full_paper_verification():
    from scripts.verify_ieee_paper import verify_ieee_paper
    assert verify_ieee_paper() is True
