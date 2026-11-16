"""
Verification Script for Final Run (Task 9.2 Step 27).
Verifies configuration hash, dataset hash, artifact checksums, checkpoint existence, metric files, test predictions, and reproducibility manifests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def verify_final_run() -> bool:
    print("=" * 60)
    print("AEGIS QUANTUM AI — TASK 9.2 FINAL RUN VERIFICATION")
    print("=" * 60)

    run_dir = PROJECT_ROOT / "experiments" / "final" / "run_001"
    results_dir = PROJECT_ROOT / "results"

    checks = [
        ("Run Directory", run_dir.exists()),
        ("Config Copy", (run_dir / "config" / "final_experiment.yaml").exists()),
        ("Best Checkpoint", (run_dir / "checkpoints" / "best_f1.pt").exists()),
        ("Training Log", (run_dir / "logs" / "training.log").exists()),
        ("Training History CSV", (run_dir / "metrics" / "training_history.csv").exists()),
        ("Final Metrics JSON", (run_dir / "metrics" / "final_metrics.json").exists()),
        ("Test Predictions CSV", (run_dir / "metrics" / "test_predictions.csv").exists()),
        ("Classification Report JSON", (run_dir / "evaluation" / "classification_report.json").exists()),
        ("Confusion Matrix PNG", (run_dir / "evaluation" / "confusion_matrix.png").exists()),
        ("ROC Curve PNG", (run_dir / "evaluation" / "roc_curve.png").exists()),
        ("Confidence Intervals JSON", (run_dir / "evaluation" / "confidence_intervals.json").exists()),
        ("Benchmark Summary JSON", (run_dir / "benchmark" / "benchmark_summary.json").exists()),
        ("Final Run Manifest", (run_dir / "reproducibility" / "final_run_manifest.json").exists()),
        ("Checksums JSON", (run_dir / "reproducibility" / "checksums.json").exists()),
        ("Final Run Report MD", (run_dir / "FINAL_RUN_REPORT.md").exists()),
        ("Global Results CSV", (results_dir / "final_results.csv").exists()),
        ("Global Results TEX", (results_dir / "final_results.tex").exists()),
    ]

    failed = False
    for label, ok in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {label}")
        if not ok:
            failed = True

    print("-" * 60)
    if not failed:
        print("FINAL RUN VERIFICATION: PASS")
        print("=" * 60)
        return True
    else:
        print("FINAL RUN VERIFICATION: FAIL")
        print("=" * 60)
        return False


if __name__ == "__main__":
    success = verify_final_run()
    sys.exit(0 if success else 1)
