"""
Task 9.5 — Automated Verification Script for Master Research Results Package.

Verifies source traceability, format consistency, figure manifests, IEEE tables,
and publication warning preservation in experiments/final_results/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "experiments" / "final_results"
IEEE_DIR = RESULTS_DIR / "ieee_tables"


def verify_master_results() -> bool:
    print("[Verify] Starting verification of Task 9.5 master results package...")

    checks = []

    required_artifacts = [
        "master_results.json",
        "master_results.csv",
        "master_results.md",
        "final_ablation_table.csv",
        "final_ablation_table.md",
        "final_ablation_table.tex",
        "quantum_contribution.md",
        "model_comparison_analysis.md",
        "statistical_summary.md",
        "confidence_intervals.md",
        "figure_manifest.json",
        "research_claims.md",
        "limitations.md",
        "publication_warnings.md",
        "MASTER_RESEARCH_RESULTS.md",
        "results_traceability.json",
    ]

    for fname in required_artifacts:
        fpath = RESULTS_DIR / fname
        exists = fpath.exists()
        non_empty = exists and fpath.stat().st_size > 50
        checks.append((f"Consolidated artifact [{fname}] exists and non-empty", non_empty))

    required_ieee_tables = [
        "table_main_results.tex",
        "table_ablation.tex",
        "table_quantum_contribution.tex",
        "table_computational_comparison.tex",
        "table_confidence_intervals.tex",
        "table_statistical_significance.tex",
    ]

    for tname in required_ieee_tables:
        tpath = IEEE_DIR / tname
        exists = tpath.exists()
        non_empty = exists and tpath.stat().st_size > 50
        checks.append((f"IEEE LaTeX Table [{tname}] exists and non-empty", non_empty))

    # Figure Manifest Check
    fig_path = RESULTS_DIR / "figure_manifest.json"
    if fig_path.exists():
        with open(fig_path, "r", encoding="utf-8") as f:
            fig_data = json.load(f)
        figs = fig_data.get("figures", [])
        checks.append(("Figure manifest registers exactly 12 publication figures", len(figs) == 12))

    # Traceability Verification
    trace_path = RESULTS_DIR / "results_traceability.json"
    if trace_path.exists():
        with open(trace_path, "r", encoding="utf-8") as f:
            trace_data = json.load(f)
        all_sources_exist = True
        for key, info in trace_data.items():
            src_file = PROJECT_ROOT / info["source"]
            if not src_file.exists():
                all_sources_exist = False
                print(f"[Traceability Error] Source file missing for {key}: {src_file}")
        checks.append(("100% of metric sources exist on disk", all_sources_exist))

    # Publication Warning Preservation
    master_md = RESULTS_DIR / "MASTER_RESEARCH_RESULTS.md"
    if master_md.exists():
        text = master_md.read_text(encoding="utf-8")
        verdict_preserved = "PUBLICATION_READY_WITH_WARNINGS" in text
        checks.append(("Master report preserves PUBLICATION_READY_WITH_WARNINGS verdict", verdict_preserved))

    passed = sum(1 for c in checks if c[1])
    total = len(checks)

    print("\n" + "=" * 60)
    for desc, status in checks:
        mark = "[PASS]" if status else "[FAIL]"
        if not status:
            print(f"{mark} {desc}")
    print("=" * 60)
    print(f"[Verify] Summary: {passed}/{total} checks passed.")

    if passed == total:
        print("[Verify] ALL MASTER RESULTS VERIFICATION CHECKS PASSED!\n")
        return True
    else:
        print("[Verify] SOME CHECKS FAILED. Review output above.\n")
        return False


if __name__ == "__main__":
    success = verify_master_results()
    sys.exit(0 if success else 1)
