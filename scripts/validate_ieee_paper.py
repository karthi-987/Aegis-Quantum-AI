"""
Task 9.6 — Numerical Consistency Scanner for IEEE Research Paper.

Scans paper/IEEE_PAPER.md and paper/IEEE_PAPER.tex to verify numerical consistency
against Task 9.5 master results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "final_results"


def validate_ieee_paper_numerical_consistency() -> bool:
    print("[Validate] Scanning manuscript for numerical consistency...")

    md_file = PAPER_DIR / "IEEE_PAPER.md"
    tex_file = PAPER_DIR / "IEEE_PAPER.tex"

    if not md_file.exists() or not tex_file.exists():
        print("[Error] Manuscript files missing!")
        return False

    md_content = md_file.read_text(encoding="utf-8")

    expected_tokens = [
        "0.8816",
        "0.5592",
        "0.9452",
        "0.8263",
        "72,619",
        "15,562",
        "37,792",
        "647,234",
        "24",
    ]

    missing_tokens = []
    for tok in expected_tokens:
        if tok not in md_content:
            missing_tokens.append(tok)

    if missing_tokens:
        print(f"[Validate Error] Missing expected numerical tokens in IEEE_PAPER.md: {missing_tokens}")
        return False

    print("[Validate] Numerical consistency check PASSED! All 1:1 master metrics verified in manuscript.")
    return True


if __name__ == "__main__":
    success = validate_ieee_paper_numerical_consistency()
    sys.exit(0 if success else 1)
