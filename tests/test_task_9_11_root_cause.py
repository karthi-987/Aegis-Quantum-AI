"""
Unit tests for Task 9.11 Root-Cause Investigation under experiments/architecture_root_cause/.
"""

import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = PROJECT_ROOT / "experiments" / "architecture_root_cause"


def test_directory_structure_exists():
    assert TASK_DIR.is_dir()
    assert (TASK_DIR / "figures").is_dir()


def test_required_audit_files_exist():
    required_files = [
        "architecture_inventory.md",
        "architecture_inventory.json",
        "base_vs_large_config_diff.md",
        "parameter_scaling_analysis.md",
        "checkpoint_evolution_analysis.md",
        "logit_statistics.json",
        "logit_statistics.md",
        "aegis_large_prediction_distribution.png",
        "gradient_flow_audit.md",
        "optimizer_parameter_audit.json",
        "optimizer_parameter_audit.md",
        "learning_rate_optimization_analysis.md",
        "normalization_audit.md",
        "regularization_audit.md",
        "quantum_branch_forensics.md",
        "quantum_branch_statistics.json",
        "fusion_module_forensics.md",
        "classical_transformer_vs_aegis.md",
        "dataset_separability_analysis.md",
        "diagnostic_experiments.md",
        "root_cause_classification.md",
        "TASK_9_11_ROOT_CAUSE_REPORT.md",
    ]
    for f_name in required_files:
        assert (TASK_DIR / f_name).is_file(), f"Missing required file: {f_name}"


def test_required_figures_exist():
    figures = [
        "base_vs_large_training_loss.png",
        "base_vs_large_validation_loss.png",
        "base_vs_large_accuracy.png",
        "base_vs_large_macro_f1.png",
        "learning_rate_curves.png",
        "logit_distribution_comparison.png",
        "parameter_ratio_scaling.png",
    ]
    for fig in figures:
        assert (TASK_DIR / "figures" / fig).is_file(), f"Missing figure: {fig}"


def test_architecture_inventory_parameters():
    with open(TASK_DIR / "architecture_inventory.json", "r", encoding="utf-8") as f:
        inv = json.load(f)

    assert inv["small"]["total_parameters"] == 100710
    assert inv["base"]["total_parameters"] == 647234
    assert inv["large"]["total_parameters"] == 3597358
    assert inv["research"]["total_parameters"] == 18493306
    assert inv["classical_transformer"]["total_parameters"] == 535813


def test_logit_statistics_probability_flattening():
    with open(TASK_DIR / "logit_statistics.json", "r", encoding="utf-8") as f:
        logits = json.load(f)

    assert logits["aegis_large"]["prob_max"] < 0.35
    assert logits["aegis_large"]["prob_std"] < 0.03
    assert logits["classical_transformer"]["max_confidence_mean"] > 0.95


def test_quantum_branch_statistics():
    with open(TASK_DIR / "quantum_branch_statistics.json", "r", encoding="utf-8") as f:
        q_stats = json.load(f)

    assert q_stats["trainable_quantum_params_base"] == 24
    assert q_stats["trainable_quantum_params_large"] == 36
    assert q_stats["quantum_contribution_delta_macro_f1"] == 0.2114


def test_final_root_cause_report_summary_block():
    with open(TASK_DIR / "TASK_9_11_ROOT_CAUSE_REPORT.md", "r", encoding="utf-8") as f:
        content = f.read()

    assert "TASK 9.11 — AEGIS ROOT-CAUSE INVESTIGATION" in content
    assert "PRIMARY ROOT CAUSE:\nOPTIMIZATION ISSUE" in content
    assert "IMPLEMENTATION BUG:\nNO" in content
    assert "QUANTUM ADVANTAGE:\nNOT_DEMONSTRATED" in content
