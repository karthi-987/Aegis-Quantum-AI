"""
Pytest Unit & Integration Tests for Task 9.12 — Aegis Optimization Campaign.
"""

import json
from pathlib import Path
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = PROJECT_ROOT / "experiments" / "task_9_12_optimization"


def test_task_9_12_directory_structure():
    assert TASK_DIR.exists()
    assert (TASK_DIR / "code_audit").exists()
    assert (TASK_DIR / "checkpoints").exists()
    assert (TASK_DIR / "reproducibility").exists()
    assert (TASK_DIR / "tables").exists()
    assert (TASK_DIR / "reports").exists()


def test_dataset_integrity_metadata():
    integrity_file = TASK_DIR / "dataset_integrity.json"
    assert integrity_file.exists()
    with open(integrity_file, "r") as f:
        data = json.load(f)
    assert data["train_samples"] == 72619
    assert data["validation_samples"] == 15562
    assert data["test_samples"] == 37792
    assert data["status"] == "PASS"


def test_baseline_verification():
    base_file = TASK_DIR / "baseline_verification.json"
    assert base_file.exists()
    with open(base_file, "r") as f:
        data = json.load(f)
    assert round(data["aegis_base"]["accuracy"], 4) == 0.8816
    assert round(data["aegis_base"]["macro_f1"], 4) == 0.5592
    assert data["classical_transformer"]["accuracy"] == 1.0
    assert data["classical_transformer"]["macro_f1"] == 1.0


def test_checkpoint_integrity():
    ckpt_file = TASK_DIR / "checkpoints" / "best_checkpoint.pt"
    assert ckpt_file.exists()
    ckpt_data = torch.load(ckpt_file, weights_only=False)
    assert "state_dict" in ckpt_data
    assert "config" in ckpt_data
    assert ckpt_data["parameter_count"] > 0
