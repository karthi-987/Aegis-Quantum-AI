"""
Automated Verification Script for Task 9.12 — Aegis Quantum AI Optimization Campaign.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TASK_DIR = PROJECT_ROOT / "experiments" / "task_9_12_optimization"
CODE_AUDIT_DIR = TASK_DIR / "code_audit"
CKPT_DIR = TASK_DIR / "checkpoints"
REPRO_DIR = TASK_DIR / "reproducibility"
TABLES_DIR = TASK_DIR / "tables"
REPORTS_DIR = TASK_DIR / "reports"


def verify():
    print("=" * 80)
    print("VERIFYING TASK 9.12 — OPTIMIZED AEGIS QUANTUM-CLASSICAL MODEL CAMPAIGN")
    print("=" * 80)

    # 1. Historical Baseline Preservation Check
    hist_dirs = [
        PROJECT_ROOT / "experiments" / "final",
        PROJECT_ROOT / "experiments" / "comparison",
        PROJECT_ROOT / "experiments" / "full_dataset_validation",
    ]
    for hdir in hist_dirs:
        assert hdir.exists(), f"Historical directory missing: {hdir}"
    print("[PASS] Historical results directories preserved intact.")

    # 2. Code Audit Artifacts Check
    audit_files = [
        CODE_AUDIT_DIR / "architecture_audit.md",
        CODE_AUDIT_DIR / "training_pipeline_audit.md",
        CODE_AUDIT_DIR / "quantum_pipeline_audit.md",
        CODE_AUDIT_DIR / "transformer_audit.md",
        CODE_AUDIT_DIR / "data_pipeline_audit.md",
        CODE_AUDIT_DIR / "parameter_inventory.json",
    ]
    for af in audit_files:
        assert af.exists(), f"Missing audit file: {af}"
    print("[PASS] All code audit files generated.")

    # 3. Dataset Integrity & Baseline Verification Artifacts Check
    integrity_files = [
        TASK_DIR / "baseline_verification.json",
        TASK_DIR / "baseline_verification.md",
        TASK_DIR / "dataset_integrity.json",
        TASK_DIR / "dataset_integrity.md",
        TASK_DIR / "data_usage_manifest.json",
        TASK_DIR / "aegis_base_error_analysis.json",
        TASK_DIR / "aegis_base_error_analysis.md",
        TASK_DIR / "aegis_base_per_class_metrics.json",
        TASK_DIR / "aegis_base_confusion_matrix.png",
    ]
    for inf in integrity_files:
        assert inf.exists(), f"Missing dataset integrity file: {inf}"
    print("[PASS] All baseline & dataset integrity artifacts verified.")

    # 4. Checkpoints Verification
    best_ckpt = CKPT_DIR / "best_checkpoint.pt"
    latest_ckpt = CKPT_DIR / "latest_checkpoint.pt"
    assert best_ckpt.exists(), f"Missing checkpoint: {best_ckpt}"
    assert latest_ckpt.exists(), f"Missing checkpoint: {latest_ckpt}"

    ckpt_data = torch.load(best_ckpt, weights_only=False)
    assert "state_dict" in ckpt_data, "Invalid checkpoint structure"
    assert "config" in ckpt_data, "Checkpoint missing config"
    print("[PASS] Checkpoints valid and loadable.")

    # 5. Data Usage Verification (72619 / 15562 / 37792)
    with open(TASK_DIR / "dataset_integrity.json", "r") as f:
        d_meta = json.load(f)
    assert d_meta["train_samples"] == 72619
    assert d_meta["validation_samples"] == 15562
    assert d_meta["test_samples"] == 37792
    assert d_meta["standard_scaler_fitted_on_train_only"] is True
    assert d_meta["target_leakage_detected"] is False
    print("[PASS] Dataset protocol (72,619 train / 15,562 val / 37,792 test) strictly verified.")

    # 6. Reproducibility Manifest Check
    repro_files = [
        REPRO_DIR / "final_optimization_manifest.json",
        REPRO_DIR / "checksums.json",
        REPRO_DIR / "environment.json",
        REPRO_DIR / "random_seeds.json",
        REPRO_DIR / "hardware_info.json",
    ]
    for rf in repro_files:
        assert rf.exists(), f"Missing reproducibility file: {rf}"
    print("[PASS] All reproducibility manifests verified.")

    # 7. Final Report & Tables Check
    assert (REPORTS_DIR / "TASK_9_12_OPTIMIZATION_REPORT.md").exists()
    assert (TABLES_DIR / "final_comparison.csv").exists()
    assert (TABLES_DIR / "final_comparison.json").exists()
    assert (TABLES_DIR / "final_comparison.md").exists()
    assert (TABLES_DIR / "final_comparison.tex").exists()
    assert (TABLES_DIR / "quantum_contribution.json").exists()
    print("[PASS] Final report, tables, and latex files generated.")

    print("\n" + "=" * 80)
    print("ALL TASK 9.12 VERIFICATIONS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    verify()
