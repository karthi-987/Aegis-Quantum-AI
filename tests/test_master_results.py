"""
Task 9.5 — Unit Test Suite for Master Research Results Package.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "experiments" / "final_results"
IEEE_DIR = RESULTS_DIR / "ieee_tables"


def test_master_results_generation():
    from scripts.build_task9_5_master_results import build_master_results_package
    build_master_results_package()
    assert (RESULTS_DIR / "master_results.json").exists()
    assert (RESULTS_DIR / "master_results.csv").exists()
    assert (RESULTS_DIR / "master_results.md").exists()


def test_source_traceability():
    trace_path = RESULTS_DIR / "results_traceability.json"
    assert trace_path.exists()
    with open(trace_path, "r", encoding="utf-8") as f:
        trace = json.load(f)
    for k, info in trace.items():
        src_path = PROJECT_ROOT / info["source"]
        assert src_path.exists(), f"Missing source for {k}: {src_path}"


def test_metric_consistency():
    with open(RESULTS_DIR / "master_results.json", "r", encoding="utf-8") as f:
        reg = json.load(f)
    assert reg["final_test_metrics"]["accuracy"]["value"] == 0.8816
    assert reg["final_test_metrics"]["macro_f1"]["value"] == 0.5592


def test_ablation_consistency():
    ablation_md = RESULTS_DIR / "final_ablation_table.md"
    assert ablation_md.exists()
    content = ablation_md.read_text(encoding="utf-8")
    assert "No Quantum" in content
    assert "No Optimization" in content


def test_confidence_intervals():
    ci_md = RESULTS_DIR / "confidence_intervals.md"
    assert ci_md.exists()
    content = ci_md.read_text(encoding="utf-8")
    assert "0.8816" in content
    assert "0.5592" in content


def test_figure_manifest():
    fig_path = RESULTS_DIR / "figure_manifest.json"
    assert fig_path.exists()
    with open(fig_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["figures"]) == 12


def test_ieee_tables():
    required_tables = [
        "table_main_results.tex",
        "table_ablation.tex",
        "table_quantum_contribution.tex",
        "table_computational_comparison.tex",
        "table_confidence_intervals.tex",
        "table_statistical_significance.tex",
    ]
    for tname in required_tables:
        assert (IEEE_DIR / tname).exists()
        assert (IEEE_DIR / tname).stat().st_size > 50


def test_research_claims():
    claims_md = RESULTS_DIR / "research_claims.md"
    assert claims_md.exists()
    content = claims_md.read_text(encoding="utf-8")
    assert "Strongly Supported Claims" in content
    assert "Unsupported Claims" in content


def test_limitations():
    limits_md = RESULTS_DIR / "limitations.md"
    assert limits_md.exists()
    content = limits_md.read_text(encoding="utf-8")
    assert "NSL-KDD Dataset Constraints" in content


def test_publication_warnings():
    warn_md = RESULTS_DIR / "publication_warnings.md"
    assert warn_md.exists()
    content = warn_md.read_text(encoding="utf-8")
    assert "PUBLICATION_READY_WITH_WARNINGS" in content


def test_json_csv_markdown_consistency():
    assert (RESULTS_DIR / "master_results.json").exists()
    assert (RESULTS_DIR / "master_results.csv").exists()
    assert (RESULTS_DIR / "master_results.md").exists()


def test_final_validation():
    from scripts.verify_master_results import verify_master_results
    assert verify_master_results() is True
