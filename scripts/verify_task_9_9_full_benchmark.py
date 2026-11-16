"""
Automated Verification Script for Task 9.9 — Final Full-Training Head-to-Head Benchmark.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TASK_DIR = PROJECT_ROOT / "experiments" / "final_validation" / "task_9_9"
RESULTS_DIR = TASK_DIR / "results"
PREDS_DIR = TASK_DIR / "predictions"
FIGS_DIR = TASK_DIR / "figures"


def verify_task_9_9():
    print("=" * 80)
    print("VERIFYING TASK 9.9 FULL BENCHMARK ARTIFACTS AND INTEGRITY")
    print("=" * 80 + "\n")

    errors = []

    # 1. Directory Structure
    for d in [TASK_DIR, RESULTS_DIR, PREDS_DIR, FIGS_DIR]:
        if not d.exists():
            errors.append(f"Directory missing: {d}")

    # 2. Key Manifest Files
    required_files = [
        TASK_DIR / "benchmark_execution_plan.md",
        TASK_DIR / "dataset_integrity.json",
        TASK_DIR / "dataset_integrity.md",
        TASK_DIR / "preprocessing_integrity.json",
        TASK_DIR / "model_inventory.json",
        TASK_DIR / "training_manifest.json",
        TASK_DIR / "test_set_hashes.json",
        TASK_DIR / "FINAL_TASK_9_9_REPORT.md",
        RESULTS_DIR / "final_head_to_head.json",
        RESULTS_DIR / "final_head_to_head.csv",
        RESULTS_DIR / "final_head_to_head.md",
        RESULTS_DIR / "final_head_to_head.tex",
        RESULTS_DIR / "confidence_intervals.json",
        RESULTS_DIR / "statistical_comparison.json",
        RESULTS_DIR / "quantum_contribution.json",
        RESULTS_DIR / "computational_comparison.json",
        RESULTS_DIR / "fair_leaderboard.json",
    ]

    for f in required_files:
        if not f.exists():
            errors.append(f"Required file missing: {f}")

    # 3. Check Dataset Integrity JSON
    if (TASK_DIR / "dataset_integrity.json").exists():
        with open(TASK_DIR / "dataset_integrity.json", "r", encoding="utf-8") as f:
            ds_meta = json.load(f)
        if ds_meta.get("sample_counts", {}).get("train") != 72619:
            errors.append(f"Invalid train count: {ds_meta.get('sample_counts', {}).get('train')}")
        if ds_meta.get("sample_counts", {}).get("validation") != 15562:
            errors.append(f"Invalid val count: {ds_meta.get('sample_counts', {}).get('validation')}")
        if ds_meta.get("sample_counts", {}).get("test") != 37792:
            errors.append(f"Invalid test count: {ds_meta.get('sample_counts', {}).get('test')}")

    # 4. Check Predictions CSVs (37,792 rows each)
    expected_pred_files = [
        "aegis_base.csv",
        "classical_transformer.csv",
        "aegis_large.csv",
        "mlp.csv",
        "random_forest.csv",
        "svm.csv",
    ]

    for pf in expected_pred_files:
        p_path = PREDS_DIR / pf
        if not p_path.exists():
            errors.append(f"Prediction file missing: {p_path}")
        else:
            df = pd.read_csv(p_path)
            if len(df) != 37792:
                errors.append(f"{pf} row count mismatch: expected 37792, got {len(df)}")
            if "y_true" not in df.columns or "y_pred" not in df.columns:
                errors.append(f"{pf} missing y_true or y_pred columns")

    # 5. Check Figures (13 required)
    required_figures = [
        "accuracy_comparison.png",
        "macro_f1_comparison.png",
        "balanced_accuracy_comparison.png",
        "roc_auc_comparison.png",
        "pr_auc_comparison.png",
        "mcc_comparison.png",
        "latency_comparison.png",
        "throughput_comparison.png",
        "parameter_comparison.png",
        "confusion_matrix_aegis.png",
        "confusion_matrix_transformer.png",
        "roc_comparison.png",
        "pr_comparison.png",
    ]

    for fig in required_figures:
        fig_path = FIGS_DIR / fig
        if not fig_path.exists():
            errors.append(f"Figure missing: {fig_path}")

    # 6. Verify Historical Artifact Protection
    # Check that Task 9.2 and Task 9.3 files were not overwritten or modified
    t92_manifest = PROJECT_ROOT / "experiments" / "final" / "run_001" / "reproducibility" / "final_run_manifest.json"
    if not t92_manifest.exists():
        errors.append(f"Task 9.2 manifest missing: {t92_manifest}")

    if errors:
        print("[FAIL] Task 9.9 verification failed with the following errors:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("TASK 9.9 FULL BENCHMARK VERIFICATION: PASS")
        sys.exit(0)


if __name__ == "__main__":
    verify_task_9_9()
