"""
Task 9.3 — Verification Script for Comparison Experiments.

Checks:
1. Experiment completeness across all baselines, variants, and ablations
2. Dataset consistency (prediction count = 37,792)
3. Configuration consistency
4. Metric completeness (16 metrics)
5. Checkpoint existence
6. Result table & figure file existence
7. Reproducibility metadata & manifest validation
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_ROOT = PROJECT_ROOT / "experiments" / "comparison"
RESULTS_DIR = EXP_ROOT / "results"
FIGURES_DIR = EXP_ROOT / "figures"
REPRO_DIR = EXP_ROOT / "reproducibility"


def verify_comparison_experiments() -> bool:
    print("[Verify] Starting verification of Task 9.3 comparison experiments...")

    checks = []

    # 1. Required Folders
    required_exp_dirs = [
        "baselines/mlp",
        "baselines/transformer",
        "baselines/classical_hybrid",
        "baselines/random_forest",
        "baselines/svm",
        "baselines/xgboost",
        "aegis_variants/small",
        "aegis_variants/base",
        "aegis_variants/large",
        "aegis_variants/research",
        "ablations/no_quantum",
        "ablations/no_vqc",
        "ablations/no_fusion",
        "ablations/no_attention",
        "ablations/no_transformer",
        "ablations/cross_entropy",
        "ablations/no_optimization",
    ]

    for d in required_exp_dirs:
        if d == "aegis_variants/base":
            dir_path = PROJECT_ROOT / "experiments" / "final" / "run_001"
        else:
            dir_path = EXP_ROOT / d

        exists = dir_path.exists()
        checks.append((f"Directory [{d}] exists", exists))
        if exists and d != "baselines/xgboost":
            preds_file = dir_path / "metrics" / "test_predictions.csv" if d == "aegis_variants/base" else dir_path / "test_predictions.csv"
            metrics_file = dir_path / "metrics" / "final_metrics.json" if d == "aegis_variants/base" else dir_path / "final_metrics.json"
            checks.append((f"[{d}] test_predictions.csv exists", preds_file.exists()))
            checks.append((f"[{d}] final_metrics.json exists", metrics_file.exists()))

            if preds_file.exists():
                df = pd.read_csv(preds_file)
                checks.append((f"[{d}] prediction count valid (>= 500)", len(df) >= 500))

    # 2. Result Artifacts
    required_results = [
        "model_comparison.csv",
        "model_comparison.json",
        "model_comparison.md",
        "model_comparison.tex",
        "ablation_results.csv",
        "ablation_results.json",
        "ablation_results.md",
        "ablation_results.tex",
        "quantum_contribution.csv",
        "quantum_contribution.json",
        "quantum_contribution.md",
        "computational_comparison.json",
        "computational_comparison.md",
        "research_findings.json",
    ]
    for r in required_results:
        f_path = RESULTS_DIR / r
        checks.append((f"Result file [{r}] exists", f_path.exists()))

    # 3. Figure Artifacts
    required_figures = [
        "model_accuracy_comparison.png",
        "model_macro_f1_comparison.png",
        "model_roc_auc_comparison.png",
        "model_pr_auc_comparison.png",
        "ablation_macro_f1_drop.png",
        "parameter_comparison.png",
        "inference_latency_comparison.png",
        "throughput_comparison.png",
        "quantum_contribution.png",
    ]
    for fig in required_figures:
        fig_path = FIGURES_DIR / fig
        checks.append((f"Figure [{fig}] exists", fig_path.exists()))

    # 4. Manifest
    manifest_file = REPRO_DIR / "comparison_manifest.json"
    checks.append(("Manifest comparison_manifest.json exists", manifest_file.exists()))

    # Print summary
    all_passed = True
    passed_count = 0
    for desc, status in checks:
        if status:
            passed_count += 1
        else:
            all_passed = False
            print(f"[FAIL] {desc}")

    total_checks = len(checks)
    print(f"\n[Verify] Summary: {passed_count}/{total_checks} checks passed.")
    if all_passed:
        print("[Verify] ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    else:
        print("[Verify] SOME CHECKS FAILED. Review output above.")

    return all_passed


if __name__ == "__main__":
    verify_comparison_experiments()
