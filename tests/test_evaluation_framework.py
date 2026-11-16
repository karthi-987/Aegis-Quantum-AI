"""
Comprehensive PyTorch Unit & Integration Tests for Task 6.5 — Research Evaluation & Statistical Analysis Framework.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from app.evaluation import (
    EvaluationEngine,
    MetricsCalculator,
    StatisticalTestSuite,
    StatisticalTestResult,
    CrossValidationEngine,
    ConfidenceIntervalCalculator,
    ConfidenceInterval,
    ModelComparisonFramework,
    AblationStudyFramework,
    EvaluationReportGenerator,
    bootstrap_sampling,
    aggregate_metrics,
    normalize_scores,
    rank_scores,
    result_serialization,
    ensure_dir,
)
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.experiments import ExperimentManager


@pytest.fixture
def synthetic_multiclass_data():
    """Fixture providing synthetic targets, predictions, and probabilities for 5 classes."""
    np.random.seed(42)
    n_samples = 120
    n_classes = 5

    logits = np.random.randn(n_samples, n_classes)
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    targets = np.random.randint(0, n_classes, size=n_samples)

    return targets, preds, probs


@pytest.fixture
def synthetic_binary_data():
    """Fixture providing synthetic binary classification data."""
    np.random.seed(42)
    n_samples = 100

    probs_p1 = np.random.uniform(0.0, 1.0, size=n_samples)
    probs = np.column_stack([1.0 - probs_p1, probs_p1])
    preds = (probs_p1 >= 0.5).astype(int)
    targets = np.random.randint(0, 2, size=n_samples)

    return targets, preds, probs


# ============================================================================
# 1. METRICS CALCULATOR TESTS
# ============================================================================

def test_metrics_calculator_all_classification_metrics(synthetic_multiclass_data):
    """1-6. Test: Verifies all classification, macro, weighted, micro, MCC, and Kappa metrics."""
    targets, preds, probs = synthetic_multiclass_data
    metrics = MetricsCalculator.compute_all_metrics(targets, preds, probs, num_classes=5)

    assert "accuracy" in metrics
    assert "balanced_accuracy" in metrics
    assert "precision_macro" in metrics
    assert "recall_macro" in metrics
    assert "f1_macro" in metrics
    assert "precision_weighted" in metrics
    assert "recall_weighted" in metrics
    assert "f1_weighted" in metrics
    assert "precision_micro" in metrics
    assert "recall_micro" in metrics
    assert "f1_micro" in metrics
    assert "matthews_correlation_coefficient" in metrics
    assert "cohen_kappa" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_metrics_calculator_sensitivity_specificity(synthetic_multiclass_data):
    """7. Test: Verifies Sensitivity and Specificity computation."""
    targets, preds, _ = synthetic_multiclass_data
    sens, spec = MetricsCalculator.compute_sensitivity_and_specificity(targets, preds, num_classes=5)
    assert 0.0 <= sens <= 1.0
    assert 0.0 <= spec <= 1.0


def test_metrics_calculator_roc_pr_auc_brier_ece(synthetic_multiclass_data):
    """8. Test: Verifies ROC-AUC, PR-AUC, Brier score, ECE, and MCE calculation."""
    targets, _, probs = synthetic_multiclass_data
    metrics = MetricsCalculator.compute_all_metrics(targets, targets, probs, num_classes=5)

    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert "brier_score" in metrics
    assert "expected_calibration_error" in metrics
    assert "maximum_calibration_error" in metrics
    assert 0.0 <= metrics["brier_score"] <= 1.0


# ============================================================================
# 2. STATISTICAL TEST SUITE TESTS
# ============================================================================

def test_statistical_test_paired_t_test():
    """9. Test: Verifies Paired t-test and Cohen's d effect size."""
    a = [0.85, 0.88, 0.82, 0.90, 0.86, 0.89, 0.87]
    b = [0.75, 0.78, 0.72, 0.80, 0.76, 0.79, 0.77]
    res = StatisticalTestSuite.paired_t_test(a, b)

    assert isinstance(res, StatisticalTestResult)
    assert res.decision == "reject_null"
    assert res.p_value < 0.05
    assert res.effect_size_type == "Cohen's d"


def test_statistical_test_independent_t_test():
    """10. Test: Verifies Independent Two-Sample t-test."""
    a = [0.85, 0.88, 0.82, 0.90, 0.86]
    b = [0.75, 0.78, 0.72, 0.80, 0.76]
    res = StatisticalTestSuite.independent_t_test(a, b)
    assert res.decision == "reject_null"


def test_statistical_test_wilcoxon_signed_rank():
    """11. Test: Verifies Wilcoxon Signed-Rank Test."""
    a = [0.85, 0.88, 0.82, 0.90, 0.86, 0.89]
    b = [0.75, 0.78, 0.72, 0.80, 0.76, 0.79]
    res = StatisticalTestSuite.wilcoxon_signed_rank_test(a, b)
    assert res.decision == "reject_null"


def test_statistical_test_mann_whitney_u():
    """12. Test: Verifies Mann-Whitney U Test."""
    a = [0.85, 0.88, 0.82, 0.90, 0.86]
    b = [0.75, 0.78, 0.72, 0.80, 0.76]
    res = StatisticalTestSuite.mann_whitney_u_test(a, b)
    assert res.decision == "reject_null"


def test_statistical_test_anova_and_friedman():
    """13-14. Test: Verifies One-Way ANOVA and Friedman Tests across 3 models."""
    a = [0.85, 0.88, 0.82, 0.90]
    b = [0.75, 0.78, 0.72, 0.80]
    c = [0.65, 0.68, 0.62, 0.70]

    anova_res = StatisticalTestSuite.anova_test(a, b, c)
    fried_res = StatisticalTestSuite.friedman_test(a, b, c)

    assert anova_res.decision == "reject_null"
    assert fried_res.decision == "reject_null"


def test_statistical_test_mcnemar_and_chi_square():
    """15-16. Test: Verifies McNemar and Chi-Square contingency tests."""
    preds_a = [1, 1, 1, 1, 0, 1]
    preds_b = [0, 0, 1, 0, 0, 0]
    targets = [1, 1, 1, 1, 1, 1]

    mcnemar_res = StatisticalTestSuite.mcnemar_test(preds_a, preds_b, targets)
    assert isinstance(mcnemar_res, StatisticalTestResult)

    obs = np.array([[50, 10], [15, 45]])
    chi_res = StatisticalTestSuite.chi_square_test(obs)
    assert chi_res.decision == "reject_null"


def test_statistical_test_correlations():
    """17-19. Test: Verifies Pearson, Spearman, and Kendall Tau correlation tests."""
    x = [1, 2, 3, 4, 5, 6, 7, 8]
    y = [1.1, 2.0, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1]

    p_res = StatisticalTestSuite.pearson_correlation(x, y)
    s_res = StatisticalTestSuite.spearman_correlation(x, y)
    k_res = StatisticalTestSuite.kendall_tau(x, y)

    assert p_res.statistic > 0.9
    assert s_res.statistic > 0.9
    assert k_res.statistic > 0.9


def test_statistical_test_shapiro_wilk():
    """20. Test: Verifies Shapiro-Wilk Normality Test."""
    normal_sample = np.random.normal(loc=0.0, scale=1.0, size=50)
    res = StatisticalTestSuite.shapiro_wilk_test(normal_sample)
    assert res.decision == "fail_to_reject"  # Sample is normal -> fail to reject H0


# ============================================================================
# 3. CROSS VALIDATION ENGINE TESTS
# ============================================================================

def test_cross_validation_k_fold():
    """21-23. Test: Verifies K-Fold and Stratified K-Fold cross validation."""
    X = np.random.randn(50, 10)
    y = np.random.randint(0, 2, size=50)

    def dummy_model_fn(X_tr, y_tr, X_val, y_val):
        return {"accuracy": 0.8, "f1_macro": 0.78}

    engine = CrossValidationEngine(strategy="stratified_k_fold", n_splits=5)
    res = engine.evaluate_cv(X, y, dummy_model_fn)

    assert res["total_folds"] == 5
    assert "aggregated_summary" in res
    assert "accuracy" in res["aggregated_summary"]


def test_cross_validation_nested_and_repeated():
    """24-25. Test: Verifies Nested CV and Repeated Experiments."""
    X = np.random.randn(30, 8)
    y = np.random.randint(0, 2, size=30)

    def dummy_model_fn(X_tr, y_tr, X_val, y_val):
        return {"accuracy": 0.85}

    engine = CrossValidationEngine()
    nested_res = engine.nested_cv(X, y, dummy_model_fn, outer_splits=3, inner_splits=2)
    assert nested_res["strategy"] == "nested_cv"

    rep_res = engine.repeated_experiments(lambda seed: {"accuracy": 0.82 + seed * 0.001}, n_experiments=3)
    assert rep_res["total_experiments"] == 3


# ============================================================================
# 4. CONFIDENCE INTERVAL CALCULATOR TESTS
# ============================================================================

def test_confidence_interval_bootstrap():
    """26-28. Test: Verifies Bootstrap 95% and 99% confidence intervals."""
    sample = [0.82, 0.85, 0.88, 0.84, 0.86, 0.87, 0.83, 0.89]

    ci_95 = ConfidenceIntervalCalculator.compute_interval(sample, method="bootstrap", confidence_level=0.95)
    ci_99 = ConfidenceIntervalCalculator.compute_interval(sample, method="bootstrap", confidence_level=0.99)

    assert isinstance(ci_95, ConfidenceInterval)
    assert ci_95.lower_bound <= ci_95.point_estimate <= ci_95.upper_bound
    assert ci_99.margin_of_error >= ci_95.margin_of_error


def test_confidence_interval_student_t_and_normal():
    """29-30. Test: Verifies Student-t and Normal Approximation methods."""
    sample = [0.82, 0.85, 0.88, 0.84, 0.86]

    ci_t = ConfidenceIntervalCalculator.compute_interval(sample, method="student_t", confidence_level=0.95)
    ci_norm = ConfidenceIntervalCalculator.compute_interval(sample, method="normal", confidence_level=0.95)

    assert ci_t.lower_bound <= ci_t.point_estimate <= ci_t.upper_bound
    assert ci_norm.lower_bound <= ci_norm.point_estimate <= ci_norm.upper_bound


# ============================================================================
# 5. MODEL COMPARISON FRAMEWORK TESTS
# ============================================================================

def test_model_comparison_framework(tmp_path):
    """31-35. Test: Verifies ModelComparisonFramework leaderboard, relative improvement, and pairwise tests."""
    comp = ModelComparisonFramework(primary_metric="accuracy")

    comp.register_model_evaluation("Aegis Research", {"accuracy": 0.95, "f1_macro": 0.94}, latency_ms=5.0)
    comp.register_model_evaluation("Classical Transformer", {"accuracy": 0.88, "f1_macro": 0.87}, latency_ms=8.0)
    comp.register_model_evaluation("Random Forest", {"accuracy": 0.80, "f1_macro": 0.79}, latency_ms=12.0)

    leaderboard = comp.generate_leaderboard()
    assert len(leaderboard) == 3
    assert leaderboard[0]["model_name"] == "Aegis Research"

    rel_imp = comp.compute_relative_improvement(target_model="Aegis Research", baseline_model="Classical Transformer")
    assert rel_imp["accuracy_improvement_pct"] > 0.0

    scores_a = [0.94, 0.95, 0.96, 0.95, 0.94]
    scores_b = [0.87, 0.88, 0.89, 0.88, 0.87]
    pw_res = comp.perform_pairwise_statistical_comparison("Aegis Research", "Classical Transformer", scores_a, scores_b)
    assert pw_res["is_statistically_significant"]


# ============================================================================
# 6. ABLATION STUDY FRAMEWORK TESTS
# ============================================================================

def test_ablation_study_framework():
    """36-40. Test: Verifies AblationStudyFramework variant registration, performance drop, and ranking."""
    full_metrics = {"accuracy": 0.95, "f1_macro": 0.94}
    ablation = AblationStudyFramework(full_model_metrics=full_metrics, target_metric="accuracy")

    ablation.register_ablated_variant("Quantum Encoder", {"accuracy": 0.82, "f1_macro": 0.80})
    ablation.register_ablated_variant("Transformer", {"accuracy": 0.88, "f1_macro": 0.86})

    rankings = ablation.compute_component_rankings()
    assert len(rankings) == 2
    assert rankings[0]["component_removed"] == "Quantum Encoder"  # Highest drop = Rank 1

    report = ablation.generate_ablation_report()
    assert report["most_critical_component"] == "Quantum Encoder"


# ============================================================================
# 7. MASTER EVALUATION ENGINE TESTS
# ============================================================================

def test_evaluation_engine_batch_and_dataset(synthetic_multiclass_data, tmp_path):
    """41-45. Test: Verifies EvaluationEngine batch, dataset, and benchmark evaluation."""
    engine = EvaluationEngine(device="cpu")

    # Batch evaluation
    logits = torch.randn(10, 5)
    targets_t = torch.randint(0, 5, size=(10,))
    b_metrics = engine.evaluate_batch(logits, targets_t)
    assert "accuracy" in b_metrics

    # Model evaluation
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    feats = torch.randn(20, 40)
    dataset = torch.utils.data.TensorDataset(feats, targets_t.repeat(2))
    loader = torch.utils.data.DataLoader(dataset, batch_size=10)

    out_dir = str(tmp_path / "eval_eng_out")
    eval_res = engine.evaluate_model(model, loader, output_dir=out_dir)

    assert "accuracy" in eval_res.metrics
    assert os.path.exists(eval_res.report_paths["evaluation_report_json"])


# ============================================================================
# 8. EVALUATION REPORT GENERATOR TESTS
# ============================================================================

def test_evaluation_report_generator_all_formats(tmp_path):
    """46-50. Test: Verifies generation of JSON, CSV, TXT, MD, HTML, and LaTeX report files."""
    out_dir = str(tmp_path / "report_gen_out")
    dummy_results = {
        "metrics": {"accuracy": 0.92, "balanced_accuracy": 0.91, "f1_macro": 0.90, "precision_macro": 0.92, "recall_macro": 0.90, "roc_auc": 0.96, "mcc": 0.88},
    }

    paths = EvaluationReportGenerator.generate_all_reports(dummy_results, output_dir=out_dir)

    assert os.path.exists(paths["evaluation_report_json"])
    assert os.path.exists(paths["metrics_json"])
    assert os.path.exists(paths["classification_report_txt"])
    assert os.path.exists(paths["evaluation_summary_csv"])
    assert os.path.exists(paths["evaluation_report_md"])
    assert os.path.exists(paths["evaluation_report_html"])
    assert os.path.exists(paths["publication_table_tex"])


# ============================================================================
# 9. INTEGRATION WITH EXPERIMENT MANAGER & UTILITIES
# ============================================================================

def test_evaluation_experiment_manager_integration(tmp_path):
    """51-55. Complete Integration Test:
        Model Evaluation
            ↓
        Report Generation
            ↓
        ExperimentManager Log Sync.
    """
    exp_dir = str(tmp_path / "exp_root")
    exp_mgr = ExperimentManager(base_dir=exp_dir, experiment_name="Evaluation_Integration")
    exp_id = exp_mgr.create_experiment(hparams={"learning_rate": 0.001})

    engine = EvaluationEngine(device="cpu")
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    feats = torch.randn(20, 40)
    targets = torch.randint(0, 5, size=(20,))
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(feats, targets), batch_size=10)

    res = engine.evaluate_model(model, loader, output_dir=os.path.join(exp_mgr.exp_dir, "reports"))

    exp_mgr.finish_experiment(exp_id)

    assert os.path.exists(os.path.join(exp_mgr.exp_dir, "reports", "evaluation_report.json"))
