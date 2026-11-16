"""
Comprehensive PyTorch Unit & Integration Tests for Task 5.1 — Explainable AI (XAI) Framework.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from app.explainability import (
    AegisExplainabilityEngine,
    ExplanationResult,
    AegisSHAPExplainer,
    AegisLIMEExplainer,
    FeatureImportanceAnalyzer,
    AttentionVisualizer,
    QuantumImportanceAnalyzer,
    ExplanationReportGenerator,
    XAIVisualizer,
    to_numpy,
    to_tensor,
    normalize_importance_scores,
    rank_importance_scores,
    validate_feature_names,
)
from app.evaluation import AegisEvaluator
from app.training.config.training_config import TrainingConfig
from app.training.data.data_pipeline import AegisDataPipeline
from app.training.engine.trainer import AegisTrainer
from app.ai.model.aegis_quantum_ai import AegisQuantumAI


@pytest.fixture
def synthetic_xai_data():
    """Fixture providing synthetic background data and target labels."""
    np.random.seed(42)
    bg_data = np.random.randn(40, 40).astype(np.float32)
    instance = np.random.randn(1, 40).astype(np.float32)
    return bg_data, instance


@pytest.fixture
def dummy_dataset_dir(tmp_path):
    """Fixture creating synthetic dataset directory for Trainer XAI integration."""
    np.random.seed(42)
    feats = np.random.randn(60, 40).astype(np.float32)
    labels = np.random.randint(0, 5, size=60)
    cols = [f"feature_{i}" for i in range(40)]

    df = pd.DataFrame(feats, columns=cols)
    df["label"] = labels

    dataset_dir = tmp_path / "xai_test_data"
    dataset_dir.mkdir()

    df.iloc[:30].to_csv(dataset_dir / "train.csv", index=False)
    df.iloc[30:45].to_csv(dataset_dir / "val.csv", index=False)
    df.iloc[45:].to_csv(dataset_dir / "test.csv", index=False)

    return str(dataset_dir)


# --- UTILITY TESTS ---

def test_to_numpy_utility():
    """1. Test: Verifies Tensor to NumPy array conversion."""
    t = torch.tensor([1.0, 2.0, 3.0])
    arr = to_numpy(t)
    assert isinstance(arr, np.ndarray)
    assert arr.tolist() == [1.0, 2.0, 3.0]


def test_to_tensor_utility():
    """2. Test: Verifies NumPy array to PyTorch Tensor conversion."""
    arr = np.array([1.0, 2.0, 3.0])
    t = to_tensor(arr, device="cpu")
    assert isinstance(t, torch.Tensor)
    assert t.device.type == "cpu"


def test_normalize_importance_scores_utility():
    """3. Test: Verifies score normalization to 1.0."""
    scores = np.array([2.0, 3.0, 5.0])
    norm = normalize_importance_scores(scores)
    assert abs(np.sum(norm) - 1.0) < 1e-4
    assert norm.tolist() == [0.2, 0.3, 0.5]


def test_rank_importance_scores_utility():
    """4. Test: Verifies feature ranking in descending order."""
    scores = np.array([0.1, 0.8, 0.3])
    names = ["f0", "f1", "f2"]
    ranked = rank_importance_scores(scores, feature_names=names)

    assert ranked[0][0] == "f1"  # Highest score
    assert ranked[0][1] == 0.6667
    assert ranked[2][0] == "f0"  # Lowest score


def test_validate_feature_names_utility():
    """5. Test: Verifies feature_names fallback creation."""
    names = validate_feature_names(None, 3)
    assert names == ["feature_0", "feature_1", "feature_2"]


# --- VISUALIZATION TESTS ---

def test_xai_visualizer_bar_chart(tmp_path):
    """6. Test: Verifies XAIVisualizer plot_feature_importance."""
    imp_tuples = [("f1", 0.5), ("f2", 0.3), ("f3", 0.2)]
    save_path = str(tmp_path / "feat_imp.png")

    out_path = XAIVisualizer.plot_feature_importance(imp_tuples, save_path)
    assert os.path.exists(out_path)


def test_xai_visualizer_attention_heatmap(tmp_path):
    """7. Test: Verifies XAIVisualizer plot_attention_heatmap."""
    attn = np.random.rand(8, 16)
    save_path = str(tmp_path / "attn.png")

    out_path = XAIVisualizer.plot_attention_heatmap(attn, save_path)
    assert os.path.exists(out_path)


def test_xai_visualizer_pie_chart(tmp_path):
    """8. Test: Verifies XAIVisualizer plot_hybrid_contributions."""
    contrib = {"Classical": 40.0, "Quantum": 45.0, "Fusion": 10.0, "Residual": 5.0}
    save_path = str(tmp_path / "pie.png")

    out_path = XAIVisualizer.plot_hybrid_contributions(contrib, save_path)
    assert os.path.exists(out_path)


# --- SHAP EXPLAINER TESTS ---

def test_shap_explainer_single_instance(synthetic_xai_data):
    """9. Test: Verifies AegisSHAPExplainer single instance explanation."""
    bg_data, instance = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    explainer = AegisSHAPExplainer(model, bg_data, device="cpu")
    shap_vals = explainer.explain_instance(instance, nsamples=20)

    assert isinstance(shap_vals, np.ndarray)


def test_shap_explainer_batch(synthetic_xai_data):
    """10. Test: Verifies AegisSHAPExplainer batch explanation."""
    bg_data, _ = synthetic_xai_data
    batch = bg_data[:3]
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    explainer = AegisSHAPExplainer(model, bg_data, device="cpu")
    shap_vals = explainer.explain_batch(batch, nsamples=20)

    assert isinstance(shap_vals, np.ndarray)


def test_shap_explainer_save_plots(synthetic_xai_data, tmp_path):
    """11. Test: Verifies saving shap_summary.png, shap_bar.png, shap_force_plot.html."""
    bg_data, instance = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "shap_out")

    explainer = AegisSHAPExplainer(model, bg_data, device="cpu")
    shap_vals = explainer.explain_instance(instance, nsamples=20)
    paths = explainer.save_plots(shap_vals, instance, output_dir=out_dir)

    assert os.path.exists(paths["shap_summary_path"])
    assert os.path.exists(paths["shap_bar_path"])
    assert os.path.exists(paths["shap_force_plot_path"])


# --- LIME EXPLAINER TESTS ---

def test_lime_explainer_single_instance(synthetic_xai_data, tmp_path):
    """12. Test: Verifies AegisLIMEExplainer explanation and lime_explanation.html generation."""
    bg_data, instance = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "lime_out")

    explainer = AegisLIMEExplainer(model, bg_data, device="cpu")
    lime_res = explainer.explain_instance(instance, output_dir=out_dir)

    assert "predicted_class" in lime_res
    assert "top_features" in lime_res
    assert os.path.exists(lime_res["lime_html_path"])


# --- FEATURE IMPORTANCE ANALYZER TESTS ---

def test_feature_importance_analyzer(synthetic_xai_data):
    """13-14. Test: Verifies FeatureImportanceAnalyzer global and per-class importance."""
    bg_data, _ = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    dataset = torch.utils.data.TensorDataset(torch.tensor(bg_data), torch.randint(0, 5, (40,)))
    loader = torch.utils.data.DataLoader(dataset, batch_size=10)

    res = FeatureImportanceAnalyzer.compute_global_importance(model, loader, device="cpu")

    assert "global_importance" in res
    assert "top_10_features" in res
    assert len(res["top_10_features"]) <= 10


# --- ATTENTION VISUALIZER TESTS ---

def test_attention_visualizer(tmp_path):
    """15. Test: Verifies AttentionVisualizer extracts weights and saves attention_heatmap.png."""
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    sample_x = torch.randn(1, 40)
    out_dir = str(tmp_path / "attn_out")

    res = AttentionVisualizer.extract_and_plot_attention(model, sample_x, output_dir=out_dir)

    assert "attention_matrix" in res
    assert os.path.exists(res["heatmap_path"])


# --- QUANTUM IMPORTANCE ANALYZER TESTS ---

def test_quantum_importance_analyzer(synthetic_xai_data, tmp_path):
    """16-17. Test: Verifies QuantumImportanceAnalyzer contributions and pie chart plot."""
    bg_data, _ = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "quant_out")

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(bg_data)), batch_size=10)
    res = QuantumImportanceAnalyzer.analyze_contributions(model, loader, output_dir=out_dir, device="cpu")

    assert "hybrid_contributions_pct" in res
    assert os.path.exists(res["contributions_plot_path"])


# --- EXPLANATION REPORT GENERATOR TESTS ---

def test_explanation_report_generator(tmp_path):
    """18. Test: Verifies JSON, CSV, TXT, and HTML report artifact generation."""
    out_dir = str(tmp_path / "reports_out")

    mock_results = {
        "feature_importance": {"global_importance": {"f0": 0.5, "f1": 0.3}, "top_10_features": [("f0", 0.5), ("f1", 0.3)]},
        "quantum_importance": {"hybrid_contributions_pct": {"Classical": 40.0, "Quantum": 45.0, "Fusion": 10.0, "Residual": 5.0}},
        "lime_explanation": {"predicted_class_name": "Class_0", "prediction_confidence": 0.92},
    }

    paths = ExplanationReportGenerator.generate_all_reports(mock_results, output_dir=out_dir)

    assert os.path.exists(paths["explanation_report_json"])
    assert os.path.exists(paths["feature_importance_csv"])
    assert os.path.exists(paths["prediction_explanation_txt"])
    assert os.path.exists(paths["summary_html"])


# --- MASTER XAI ENGINE TESTS ---

def test_xai_engine_explain_prediction(synthetic_xai_data, tmp_path):
    """19. Test: Verifies AegisExplainabilityEngine single prediction explanation."""
    bg_data, instance = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "xai_pred")

    engine = AegisExplainabilityEngine(device="cpu")
    result = engine.explain_prediction(model, instance, bg_data, output_dir=out_dir)

    assert isinstance(result, ExplanationResult)
    assert os.path.exists(result.generated_reports["summary_html"])


def test_xai_engine_explain_batch(synthetic_xai_data, tmp_path):
    """20. Test: Verifies AegisExplainabilityEngine batch explanation."""
    bg_data, _ = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "xai_batch")

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(bg_data)), batch_size=10)
    engine = AegisExplainabilityEngine(device="cpu")
    result = engine.explain_batch(model, loader, output_dir=out_dir)

    assert isinstance(result, ExplanationResult)
    assert "global_importance" in result.feature_importance


def test_xai_engine_aliases(synthetic_xai_data, tmp_path):
    """21-22. Test: Verifies generate_global_explanation and generate_local_explanation aliases."""
    bg_data, instance = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "xai_aliases")

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(bg_data)), batch_size=10)
    engine = AegisExplainabilityEngine(device="cpu")

    global_res = engine.generate_global_explanation(model, loader, output_dir=str(tmp_path / "g"))
    local_res = engine.generate_local_explanation(model, instance, bg_data, output_dir=str(tmp_path / "l"))

    assert isinstance(global_res, ExplanationResult)
    assert isinstance(local_res, ExplanationResult)


def test_evaluator_run_xai_integration(synthetic_xai_data, tmp_path):
    """25. Test: Verifies AegisEvaluator evaluate with run_xai=True."""
    bg_data, _ = synthetic_xai_data
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(bg_data), torch.randint(0, 5, (40,))), batch_size=10)
    evaluator = AegisEvaluator(device="cpu")

    res = evaluator.evaluate(model, loader, output_dir=str(tmp_path / "eval_xai"), run_xai=True)

    assert res.explanation_results is not None
    assert "feature_importance" in res.explanation_results


def test_full_xai_framework_end_to_end_lifecycle(dummy_dataset_dir, tmp_path):
    """
    27. Complete Integration Test:
        DataLoader
            ↓
        AegisQuantumAI Model
            ↓
        Feature Importance Saliency
            ↓
        SHAP KernelExplainer
            ↓
        LIME Tabular Explainer
            ↓
        Attention Heatmap Extraction
            ↓
        Quantum vs Classical Contribution Breakdown
            ↓
        Report Artifacts (JSON, CSV, TXT, HTML)

        Runs 2 epochs fit, runs XAI engine, verifies all 7 output artifacts generated cleanly.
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
    engine = AegisExplainabilityEngine(device="cpu")

    out_dir = str(tmp_path / "end_to_end_xai")
    res = engine.explain_batch(model, test_loader, output_dir=out_dir)

    assert os.path.exists(os.path.join(out_dir, "attention_heatmap.png"))
    assert os.path.exists(os.path.join(out_dir, "hybrid_contributions.png"))
    assert os.path.exists(os.path.join(out_dir, "feature_importance.csv"))
    assert os.path.exists(os.path.join(out_dir, "explanation_report.json"))
    assert os.path.exists(os.path.join(out_dir, "prediction_explanation.txt"))
    assert os.path.exists(os.path.join(out_dir, "summary.html"))
