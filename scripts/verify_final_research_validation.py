"""
Task 9.4 — Verification Script for Final Research Validation.

Verifies existence, completeness, and validity of all audit artifacts in experiments/final_validation/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PROJECT_ROOT / "experiments" / "final_validation"


def verify_final_research_validation() -> bool:
    print("[Verify] Starting verification of Task 9.4 audit artifacts...")

    checks = []

    required_audit_files = [
        "project_audit.json",
        "project_audit.md",
        "data_leakage_audit.json",
        "data_leakage_audit.md",
        "class_distribution_audit.json",
        "class_distribution_audit.md",
        "task92_metric_consistency.json",
        "task92_metric_consistency.md",
        "task93_result_consistency.json",
        "task93_result_consistency.md",
        "suspicious_results_audit.json",
        "suspicious_results_audit.md",
        "no_optimization_audit.json",
        "no_optimization_audit.md",
        "multiseed_audit.json",
        "multiseed_audit.md",
        "checkpoint_integrity.json",
        "checkpoint_integrity.md",
        "reproducibility_audit.json",
        "reproducibility_audit.md",
        "statistical_validity_audit.json",
        "statistical_validity_audit.md",
        "figure_audit.json",
        "figure_audit.md",
        "table_audit.json",
        "table_audit.md",
        "FINAL_RESEARCH_VALIDATION_REPORT.md",
    ]

    for fname in required_audit_files:
        fpath = AUDIT_DIR / fname
        exists = fpath.exists()
        non_empty = exists and fpath.stat().st_size > 50
        checks.append((f"Artifact [{fname}] exists and non-empty", non_empty))

    # Detailed Content Checks
    leakage_json = AUDIT_DIR / "data_leakage_audit.json"
    if leakage_json.exists():
        with open(leakage_json, "r", encoding="utf-8") as f:
            ldata = json.load(f)
        checks.append(("Data leakage audit status == PASS", ldata.get("audit_status") == "PASS"))

    t92_json = AUDIT_DIR / "task92_metric_consistency.json"
    if t92_json.exists():
        with open(t92_json, "r", encoding="utf-8") as f:
            tdata = json.load(f)
        checks.append(("Task 9.2 metric audit status == PASS", tdata.get("audit_status") == "PASS"))

    fig_json = AUDIT_DIR / "figure_audit.json"
    if fig_json.exists():
        with open(fig_json, "r", encoding="utf-8") as f:
            fdata = json.load(f)
        checks.append(("Figure audit status == PASS", fdata.get("audit_status") == "PASS"))

    report_md = AUDIT_DIR / "FINAL_RESEARCH_VALIDATION_REPORT.md"
    if report_md.exists():
        text = report_md.read_text(encoding="utf-8")
        verdict_found = "PUBLICATION_READY_WITH_WARNINGS" in text or "PUBLICATION_READY" in text
        checks.append(("Final Validation Report contains valid verdict", verdict_found))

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
        print("[Verify] ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!\n")
        return True
    else:
        print("[Verify] SOME CHECKS FAILED. Review output above.\n")
        return False


if __name__ == "__main__":
    success = verify_final_research_validation()
    sys.exit(0 if success else 1)
