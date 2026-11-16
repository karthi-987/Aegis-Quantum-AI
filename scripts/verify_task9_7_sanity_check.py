"""
Task 9.7 — Automated Verification Script for Independent Sanity Check Audit.

Read-only verification of all sanity check audit artifacts in
experiments/final_validation/sanity_check/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SANITY_DIR = PROJECT_ROOT / "experiments" / "final_validation" / "sanity_check"


def verify_task9_7_sanity_check() -> bool:
    print("[Verify] Starting verification of Task 9.7 forensic audit artifacts...")

    checks = []

    required_artifacts = [
        "README.md",
        "FINAL_SANITY_CHECK_REPORT.md",
        "sanity_check_summary.json",
        "dataset_integrity_audit.json",
        "dataset_integrity_audit.md",
        "preprocessing_audit.json",
        "preprocessing_audit.md",
        "leakage_audit.json",
        "leakage_audit.md",
        "label_leakage_audit.json",
        "label_leakage_audit.md",
        "test_isolation_audit.json",
        "test_isolation_audit.md",
        "metric_recalculation.json",
        "metric_recalculation.md",
        "baseline_integrity.json",
        "baseline_integrity.md",
        "prediction_independence.json",
        "prediction_independence.md",
        "checkpoint_sanity_audit.json",
        "checkpoint_sanity_audit.md",
        "ablation_integrity.json",
        "ablation_integrity.md",
        "statistical_validity.json",
        "statistical_validity.md",
        "final_model_comparison.json",
        "final_model_comparison.md",
    ]

    for fname in required_artifacts:
        fpath = SANITY_DIR / fname
        exists = fpath.exists()
        non_empty = exists and fpath.stat().st_size > 50
        checks.append((f"Sanity Check Artifact [{fname}] exists and non-empty", non_empty))

    # Content Verification
    summary_json = SANITY_DIR / "sanity_check_summary.json"
    if summary_json.exists():
        with open(summary_json, "r", encoding="utf-8") as f:
            sdata = json.load(f)
        checks.append(("Data leakage status == PASS (0.0% overlap)", "0.0%" in sdata.get("train_test_leakage", "")))
        checks.append(("Task 9.2 metric recalculation == PASS", "PASS" in sdata.get("task92_metrics", "")))
        checks.append(("Overall scientific verdict == VALID_WITH_WARNINGS", sdata.get("overall_scientific_verdict") == "VALID_WITH_WARNINGS"))
        checks.append(("Aegis beat Transformer == NO", sdata.get("aegis_vs_transformer", {}).get("did_aegis_beat_transformer") == "NO"))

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
        print("[Verify] ALL TASK 9.7 SANITY CHECK VERIFICATION CHECKS PASSED!\n")
        return True
    else:
        print("[Verify] SOME CHECKS FAILED. Review output above.\n")
        return False


if __name__ == "__main__":
    success = verify_task9_7_sanity_check()
    sys.exit(0 if success else 1)
