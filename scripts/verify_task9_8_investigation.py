"""
Task 9.8 — Automated Verification Script for Forensic Investigation.

Read-only verification of all 23 audit files in
experiments/final_validation/task_9_8/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK98_DIR = PROJECT_ROOT / "experiments" / "final_validation" / "task_9_8"


def verify_task9_8_investigation() -> bool:
    print("[Verify] Starting verification of Task 9.8 forensic investigation artifacts...")

    checks = []

    required_artifacts = [
        "README.md",
        "project_execution_map.json",
        "project_execution_map.md",
        "dataset_identity_audit.json",
        "test_set_consistency.md",
        "data_leakage_forensic_audit.json",
        "data_leakage_forensic_audit.md",
        "label_encoding_audit.md",
        "model_forward_path_audit.json",
        "ablation_implementation_audit.md",
        "checkpoint_reuse_audit.json",
        "prediction_provenance_audit.csv",
        "independent_metric_recomputation.json",
        "class_distribution_audit.md",
        "no_optimization_forensic_audit.md",
        "random_initialization_audit.md",
        "transformer_100_percent_audit.md",
        "aegis_large_100_percent_audit.md",
        "quantum_component_audit.md",
        "experiment_configuration_comparison.csv",
        "root_cause_classification.json",
        "IEEE_claim_validation.md",
        "TASK_9_8_FINAL_FORENSIC_REPORT.md",
    ]

    for fname in required_artifacts:
        fpath = TASK98_DIR / fname
        exists = fpath.exists()
        non_empty = exists and fpath.stat().st_size > 50
        checks.append((f"Task 9.8 Forensic Artifact [{fname}] exists and non-empty", non_empty))

    # Content Checks
    leakage_json = TASK98_DIR / "data_leakage_forensic_audit.json"
    if leakage_json.exists():
        with open(leakage_json, "r", encoding="utf-8") as f:
            ldata = json.load(f)
        checks.append(("Data leakage status == PASS (0.0% overlap)", ldata.get("leakage_status") == "PASS"))

    recalc_json = TASK98_DIR / "independent_metric_recomputation.json"
    if recalc_json.exists():
        with open(recalc_json, "r", encoding="utf-8") as f:
            mdata = json.load(f)
        checks.append(("Independent metric recalculation match == TRUE", mdata.get("match") is True))

    report_md = TASK98_DIR / "TASK_9_8_FINAL_FORENSIC_REPORT.md"
    if report_md.exists():
        text = report_md.read_text(encoding="utf-8")
        checks.append(("Final Forensic Report contains mandatory status block", "TASK 9.8 STATUS:" in text))
        checks.append(("Final Forensic Report contains scientific verdict", "SCIENTIFIC VERDICT:" in text))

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
        print("[Verify] ALL TASK 9.8 FORENSIC VERIFICATION CHECKS PASSED!\n")
        return True
    else:
        print("[Verify] SOME CHECKS FAILED. Review output above.\n")
        return False


if __name__ == "__main__":
    success = verify_task9_8_investigation()
    sys.exit(0 if success else 1)
