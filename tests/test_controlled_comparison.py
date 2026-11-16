"""
Unit & Integration Test Suite for Task 9.3 — Controlled Baseline, Ablation & Statistical Comparison Experiments.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import numpy as np
import torch

from app.ai.model.model_config import AegisModelConfig
from app.ai.model.model_factory import AegisModelFactory
from app.evaluation.confidence_intervals import ConfidenceIntervalCalculator
from app.evaluation.model_comparison import ModelComparisonFramework
from app.evaluation.statistical_tests import StatisticalTestSuite
from scripts.audit_task9_2_metrics import run_metric_audit
from scripts.run_task9_3_experiments import (
    MLPBaseline,
    TransformerBaseline,
    ClassicalHybridBaseline,
    AblationNoQuantum,
    AblationNoVQC,
    AblationNoFusion,
    AblationNoAttention,
    AblationNoTransformer,
)


def test_metric_audit_execution():
    """Verifies that Task 9.2 metric audit completes successfully."""
    audit_status = run_metric_audit()
    assert audit_status is True, "Task 9.2 metric audit failed!"


def test_baseline_model_creation():
    """Verifies instantiation and forward pass of classical baselines."""
    x = torch.randn(4, 40)

    mlp = MLPBaseline()
    out_mlp = mlp(x)
    assert out_mlp.shape == (4, 5)

    trans = TransformerBaseline()
    out_trans = trans(x)
    assert out_trans.shape == (4, 5)

    hybrid = ClassicalHybridBaseline()
    out_hybrid = hybrid(x)
    assert out_hybrid.shape == (4, 5)


def test_aegis_variant_creation():
    """Verifies Aegis model variants (small, base, large, research)."""
    x = torch.randn(4, 40)
    for preset in ["small", "base", "large", "research"]:
        model = AegisModelFactory.create_model(preset)
        out = model(x)
        assert out.shape == (4, 5)
        assert model.parameter_count() > 0


def test_ablation_model_creation():
    """Verifies instantiation and forward pass of all component ablations."""
    x = torch.randn(4, 40)
    cfg = AegisModelConfig.from_preset("small")

    ab1 = AblationNoQuantum(cfg)
    assert ab1(x).shape == (4, 5)

    ab2 = AblationNoVQC(cfg)
    assert ab2(x).shape == (4, 5)

    ab3 = AblationNoFusion(cfg)
    assert ab3(x).shape == (4, 5)

    ab4 = AblationNoAttention(cfg)
    assert ab4(x).shape == (4, 5)

    ab5 = AblationNoTransformer(cfg)
    assert ab5(x).shape == (4, 5)


def test_confidence_interval_calculator():
    """Verifies 95% Confidence Interval calculation."""
    sample = [0.85, 0.88, 0.87, 0.86, 0.89, 0.88, 0.87, 0.86, 0.88, 0.87]
    ci = ConfidenceIntervalCalculator.compute_interval(sample, metric_name="Accuracy", confidence_level=0.95)
    assert ci.metric_name == "Accuracy"
    assert ci.lower_bound <= ci.point_estimate <= ci.upper_bound
    assert ci.confidence_level == 0.95


def test_statistical_test_suite():
    """Verifies statistical hypothesis testing methods."""
    a = [0.88, 0.885, 0.882, 0.884, 0.883]
    b = [0.85, 0.852, 0.851, 0.853, 0.850]

    t_res = StatisticalTestSuite.paired_t_test(a, b)
    assert t_res.test_name == "Paired Student t-test"
    assert t_res.p_value < 0.05
    assert t_res.decision == "reject_null"

    w_res = StatisticalTestSuite.wilcoxon_signed_rank_test(a, b)
    assert w_res.test_name == "Wilcoxon Signed-Rank Test"


def test_model_comparison_framework():
    """Verifies leaderboard ranking and relative improvement calculation."""
    framework = ModelComparisonFramework(primary_metric="Macro F1")
    framework.register_model_evaluation("Aegis Base", {"Macro F1": 0.5592, "Accuracy": 0.8816})
    framework.register_model_evaluation("Transformer", {"Macro F1": 0.5400, "Accuracy": 0.8600})

    leaderboard = framework.generate_leaderboard()
    assert len(leaderboard) == 2
    assert leaderboard[0]["model_name"] == "Aegis Base"

    rel_imp = framework.compute_relative_improvement(target_model="Aegis Base", baseline_model="Transformer")
    assert "Macro F1_improvement_pct" in rel_imp
    assert rel_imp["Macro F1_improvement_pct"] > 0
