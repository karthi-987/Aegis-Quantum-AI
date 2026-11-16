"""
Comprehensive PyTorch Unit & Integration Tests for Task 4.6 — Model Evaluation & Performance Analysis.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from app.evaluation import (
    AegisEvaluator,
    EvaluationResults,
    EvaluationMetricsCalculator,
    ConfusionMatrixAnalyzer,
    ROCAnalyzer,
    CalibrationAnalyzer,
    PredictionAnalyzer,
    EvaluationReportGenerator,
    safe_divide,
    validate_probabilities,
    validate_predictions_and_targets,
    calculate_entropy,
    get_evaluation_device,
)
from app.training.config.training_config import TrainingConfig
from app.training.data.data_pipeline import AegisDataPipeline
from app.training.engine.trainer import AegisTrainer
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.checkpoint import CheckpointManager


@pytest.fixture
def synthetic_eval_data():
    """Fixture providing synthetic probabilities and targets for evaluation testing."""
    np.random.seed(42)
    num_samples = 100
    num_classes = 5

    logits = np.random.randn(num_samples, num_classes)
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    targets = np.random.randint(0, num_classes, size=num_samples)

    return targets, preds, probs


@pytest.fixture
def dummy_dataset_dir(tmp_path):
    """Fixture creating synthetic CSV dataset directory for Trainer integration test."""
    np.random.seed(42)
    feats = np.random.randn(60, 40).astype(np.float32)
    labels = np.random.randint(0, 5, size=60)
    cols = [f"feature_{i}" for i in range(40)]

    df = pd.DataFrame(feats, columns=cols)
    df["label"] = labels

    dataset_dir = tmp_path / "eval_test_data"
    dataset_dir.mkdir()

    df.iloc[:30].to_csv(dataset_dir / "train.csv", index=False)
    df.iloc[30:45].to_csv(dataset_dir / "val.csv", index=False)
    df.iloc[45:].to_csv(dataset_dir / "test.csv", index=False)

    return str(dataset_dir)


# --- UTILITY TESTS ---

def test_safe_divide_utility():
    """1. Test: Verifies safe_divide with normal and zero denominators."""
    assert safe_divide(10.0, 2.0) == 5.0
    assert safe_divide(10.0, 0.0, default=0.0) == 0.0


def test_validate_probabilities_utility():
    """2. Test: Verifies validate_probabilities handles valid and invalid distributions."""
    valid_probs = np.array([[0.7, 0.3], [0.1, 0.9]])
    validate_probabilities(valid_probs)  # Should pass without error

    invalid_probs = np.array([[-0.1, 1.1], [0.5, 0.5]])
    with pytest.raises(ValueError, match="Probabilities must be bounded"):
        validate_probabilities(invalid_probs)


def test_validate_predictions_and_targets_utility():
    """3. Test: Verifies shape and length checking."""
    preds = np.array([0, 1, 2])
    targets = np.array([0, 1, 2])
    validate_predictions_and_targets(preds, targets)

    with pytest.raises(ValueError, match="Length mismatch"):
        validate_predictions_and_targets(preds, np.array([0, 1]))


def test_calculate_entropy_utility():
    """4. Test: Verifies Shannon entropy calculation."""
    # Deterministic probability [1.0, 0.0] => 0 entropy
    p_det = np.array([[1.0, 0.0]])
    ent_det = calculate_entropy(p_det)
    assert abs(ent_det[0]) < 1e-4

    # Uniform probability [0.5, 0.5] => log(2) ~ 0.6931 entropy
    p_unif = np.array([[0.5, 0.5]])
    ent_unif = calculate_entropy(p_unif)
    assert abs(ent_unif[0] - np.log(2)) < 1e-3


def test_get_evaluation_device_utility():
    """5. Test: Verifies device resolution."""
    dev_cpu = get_evaluation_device("cpu")
    assert dev_cpu.type == "cpu"


# --- METRICS CALCULATOR TESTS ---

def test_metrics_calculator_computation(synthetic_eval_data):
    """6. Test: Verifies classification metrics computation."""
    targets, preds, probs = synthetic_eval_data
    metrics = EvaluationMetricsCalculator.compute_all_metrics(targets, preds, probs, num_classes=5)

    assert "accuracy" in metrics
    assert "balanced_accuracy" in metrics
    assert "precision_macro" in metrics
    assert "recall_macro" in metrics
    assert "f1_macro" in metrics
    assert "f1_weighted" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_metrics_calculator_mcc_and_kappa(synthetic_eval_data):
    """7. Test: Verifies MCC and Cohen's Kappa."""
    targets, preds, probs = synthetic_eval_data
    metrics = EvaluationMetricsCalculator.compute_all_metrics(targets, preds, probs, num_classes=5)

    assert "matthews_correlation_coefficient" in metrics
    assert "cohen_kappa" in metrics
    assert -1.0 <= metrics["matthews_correlation_coefficient"] <= 1.0


def test_metrics_calculator_top_k(synthetic_eval_data):
    """8. Test: Verifies Top-3 and Top-5 accuracy calculation."""
    targets, preds, probs = synthetic_eval_data
    top3 = EvaluationMetricsCalculator.compute_top_k_accuracy(targets, probs, k=3)
    top5 = EvaluationMetricsCalculator.compute_top_k_accuracy(targets, probs, k=5)

    assert 0.0 <= top3 <= 1.0
    assert 0.0 <= top5 <= 1.0
    assert top5 >= top3


# --- CONFUSION MATRIX TESTS ---

def test_confusion_matrix_analysis(synthetic_eval_data, tmp_path):
    """9-11. Test: Verifies confusion matrix stats and plot generation."""
    targets, preds, _ = synthetic_eval_data
    out_dir = str(tmp_path / "cm_out")

    cm_res = ConfusionMatrixAnalyzer.analyze_and_plot(targets, preds, output_dir=out_dir)

    assert "raw_confusion_matrix" in cm_res
    assert "normalized_confusion_matrix" in cm_res
    assert "per_class_statistics" in cm_res
    assert os.path.exists(cm_res["plot_path"])


# --- ROC & PR ANALYSIS TESTS ---

def test_roc_and_pr_analysis(synthetic_eval_data, tmp_path):
    """12-14. Test: Verifies One-vs-Rest ROC-AUC, PR curves, and plot generation."""
    targets, _, probs = synthetic_eval_data
    out_dir = str(tmp_path / "roc_out")

    roc_res = ROCAnalyzer.analyze_and_plot(targets, probs, output_dir=out_dir)

    assert "macro_auc" in roc_res
    assert "micro_auc" in roc_res
    assert "mean_average_precision" in roc_res
    assert os.path.exists(roc_res["roc_plot_path"])
    assert os.path.exists(roc_res["pr_plot_path"])


# --- CALIBRATION TESTS ---

def test_calibration_analysis(synthetic_eval_data, tmp_path):
    """15-16. Test: Verifies ECE, MCE calculation and plot generation."""
    targets, _, probs = synthetic_eval_data
    out_dir = str(tmp_path / "cal_out")

    cal_res = CalibrationAnalyzer.analyze_and_plot(targets, probs, num_bins=10, output_dir=out_dir)

    assert "expected_calibration_error" in cal_res
    assert "maximum_calibration_error" in cal_res
    assert 0.0 <= cal_res["expected_calibration_error"] <= 1.0
    assert os.path.exists(cal_res["reliability_diagram_path"])
    assert os.path.exists(cal_res["confidence_histogram_path"])


# --- PREDICTION ANALYZER TESTS ---

def test_prediction_analyzer(synthetic_eval_data):
    """17-18. Test: Verifies prediction confidence statistics and error counts."""
    targets, preds, probs = synthetic_eval_data

    pred_res = PredictionAnalyzer.analyze(targets, preds, probs)

    assert "correct_count" in pred_res
    assert "incorrect_count" in pred_res
    assert "high_confidence_errors" in pred_res
    assert "low_confidence_errors" in pred_res
    assert "mean_entropy" in pred_res


# --- REPORT GENERATOR TESTS ---

def test_report_generator(synthetic_eval_data, tmp_path):
    """19. Test: Verifies JSON, CSV, and TXT report artifact generation."""
    targets, preds, probs = synthetic_eval_data
    out_dir = str(tmp_path / "reports_out")

    metrics = EvaluationMetricsCalculator.compute_all_metrics(targets, preds, probs)
    cm_res = ConfusionMatrixAnalyzer.analyze_and_plot(targets, preds, output_dir=out_dir)
    cal_res = CalibrationAnalyzer.analyze_and_plot(targets, probs, output_dir=out_dir)
    pred_res = PredictionAnalyzer.analyze(targets, preds, probs)

    res_dict = {
        "metrics": metrics,
        "confusion_matrix": cm_res,
        "calibration": cal_res,
        "prediction_analysis": pred_res,
        "evaluation_duration_sec": 1.23,
    }

    report_paths = EvaluationReportGenerator.generate_all_reports(res_dict, output_dir=out_dir)

    assert os.path.exists(report_paths["evaluation_report_json"])
    assert os.path.exists(report_paths["metrics_json"])
    assert os.path.exists(report_paths["classification_report_txt"])
    assert os.path.exists(report_paths["evaluation_summary_csv"])


# --- MASTER EVALUATOR TESTS ---

def test_evaluator_predict_proba_and_predict():
    """20-21. Test: Verifies AegisEvaluator batch inference."""
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    feats = torch.randn(20, 40)
    targets = torch.randint(0, 5, size=(20,))
    dataset = torch.utils.data.TensorDataset(feats, targets)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=10)

    evaluator = AegisEvaluator(device="cpu")
    probs, targs = evaluator.predict_proba(model, dataloader)
    preds = evaluator.predict(model, dataloader)

    assert probs.shape == (20, 5)
    assert len(preds) == 20
    assert len(targs) == 20


def test_evaluator_evaluate_batch():
    """22. Test: Verifies mini-batch evaluation."""
    evaluator = AegisEvaluator(device="cpu")
    logits = torch.randn(16, 5)
    targets = torch.randint(0, 5, size=(16,))

    metrics = evaluator.evaluate_batch(logits, targets)
    assert "accuracy" in metrics


def test_evaluator_evaluate_full_dataset(tmp_path):
    """23. Test: Verifies full dataset evaluation producing EvaluationResults."""
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    feats = torch.randn(30, 40)
    targets = torch.randint(0, 5, size=(30,))
    dataset = torch.utils.data.TensorDataset(feats, targets)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=10)

    out_dir = str(tmp_path / "eval_results")
    evaluator = AegisEvaluator(device="cpu")

    results = evaluator.evaluate(model, dataloader, output_dir=out_dir)

    assert isinstance(results, EvaluationResults)
    assert "accuracy" in results.metrics
    assert os.path.exists(os.path.join(out_dir, "confusion_matrix.png"))
    assert os.path.exists(os.path.join(out_dir, "evaluation_report.json"))


def test_evaluator_saved_checkpoint(tmp_path):
    """24. Test: Verifies evaluation of saved checkpoint model."""
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    ckpt_path = str(ckpt_dir / "test_model.pt")

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    CheckpointManager.save_checkpoint(model, save_path=ckpt_path, epoch=1, best_val_score=0.5)

    feats = torch.randn(20, 40)
    targets = torch.randint(0, 5, size=(20,))
    dataloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(feats, targets), batch_size=10)

    evaluator = AegisEvaluator(device="cpu")
    results = evaluator.evaluate_saved_checkpoint(ckpt_path, dataloader, output_dir=str(tmp_path / "out"))

    assert "accuracy" in results.metrics


def test_edge_case_perfect_predictions():
    """26. Test: Edge case — 100% perfect predictions."""
    y_true = np.array([0, 1, 2, 3, 4])
    y_pred = np.array([0, 1, 2, 3, 4])
    y_prob = np.eye(5)

    metrics = EvaluationMetricsCalculator.compute_all_metrics(y_true, y_pred, y_prob, num_classes=5)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0


def test_trainer_fit_auto_evaluation(dummy_dataset_dir):
    """
    27-28. Full End-to-End Integration Test:
    Verifies AegisTrainer.fit() runs training, automatically loads best checkpoint,
    executes evaluation suite, and populates evaluation_summary and evaluation_report_paths.
    """
    config = TrainingConfig(
        dataset_path=dummy_dataset_dir,
        epochs=2,
        batch_size=16,
        learning_rate=0.001,
    )

    pipeline = AegisDataPipeline(config, target_column="label")
    train_loader, val_loader, test_loader, _ = pipeline.setup_pipeline()

    model = AegisQuantumAI(input_dim=40, num_classes=5)
    trainer = AegisTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )

    fit_results = trainer.fit()

    assert "evaluation_summary" in fit_results
    assert "evaluation_report_paths" in fit_results
    assert "accuracy" in fit_results["evaluation_summary"]
    assert os.path.exists(fit_results["evaluation_report_paths"]["evaluation_report_json"])
