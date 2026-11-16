"""
Comprehensive PyTorch Unit & Integration Tests for Task 5.4 — Explainable AI (XAI) Module.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch

from app.explainability import (
    AegisExplainer,
    AegisExplainabilityEngine,
    ExplanationResult,
    GradientSaliencyAnalyzer,
    FeatureImportanceAnalyzer,
    AttentionVisualizer,
    AegisSHAPExplainer,
    AegisLIMEExplainer,
    ExplanationReportGenerator,
    to_numpy,
    to_tensor,
    normalize_importance_scores,
    rank_importance_scores,
)
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.checkpoint import CheckpointManager


@pytest.fixture
def synthetic_sample():
    """Fixture providing synthetic feature sample array and tensor."""
    np.random.seed(42)
    sample_np = np.random.randn(1, 40).astype(np.float32)
    sample_tensor = torch.tensor(sample_np)
    return sample_np, sample_tensor


@pytest.fixture
def trained_checkpoint_path(tmp_path):
    """Fixture saving dummy AegisQuantumAI model checkpoint."""
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    ckpt_path = str(tmp_path / "test_checkpoint.pt")
    CheckpointManager.save_checkpoint(
        model=model,
        save_path=ckpt_path,
        epoch=1,
        best_val_score=0.5,
    )
    return ckpt_path


# --- SALIENCY TESTS ---

def test_vanilla_saliency(synthetic_sample):
    """1. Test: Verifies Vanilla Gradient saliency computation."""
    sample_np, _ = synthetic_sample
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    sal = GradientSaliencyAnalyzer.compute_vanilla_saliency(model, sample_np, device="cpu")
    assert isinstance(sal, np.ndarray)
    assert sal.shape == (1, 40)


def test_integrated_gradients(synthetic_sample):
    """2. Test: Verifies Integrated Gradients computation."""
    sample_np, _ = synthetic_sample
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    ig = GradientSaliencyAnalyzer.compute_integrated_gradients(model, sample_np, steps=10, device="cpu")
    assert isinstance(ig, np.ndarray)
    assert ig.shape == (1, 40)


def test_smoothgrad(synthetic_sample):
    """3. Test: Verifies SmoothGrad computation."""
    sample_np, _ = synthetic_sample
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    sg = GradientSaliencyAnalyzer.compute_smoothgrad(model, sample_np, n_samples=5, device="cpu")
    assert isinstance(sg, np.ndarray)
    assert sg.shape == (1, 40)


def test_analyze_all_saliency(synthetic_sample):
    """4. Test: Verifies analyze_all_saliency combines maps."""
    sample_np, _ = synthetic_sample
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    res = GradientSaliencyAnalyzer.analyze_all_saliency(model, sample_np, device="cpu")
    assert "vanilla_saliency" in res
    assert "integrated_gradients" in res
    assert "smoothgrad" in res


# --- FEATURE IMPORTANCE TESTS ---

def test_local_importance(synthetic_sample):
    """5. Test: Verifies FeatureImportanceAnalyzer compute_local_importance."""
    sample_np, _ = synthetic_sample
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    res = FeatureImportanceAnalyzer.compute_local_importance(model, sample_np, device="cpu")
    assert "target_class" in res
    assert "top_10_features" in res


def test_get_top_k_features():
    """6. Test: Verifies FeatureImportanceAnalyzer get_top_k_features."""
    scores = np.array([0.1, 0.5, 0.3, 0.9, 0.2])
    names = ["f0", "f1", "f2", "f3", "f4"]

    top3 = FeatureImportanceAnalyzer.get_top_k_features(scores, feature_names=names, k=3)
    assert len(top3) == 3
    assert top3[0][0] == "f3"  # Highest score


# --- ATTENTION VISUALIZER TESTS ---

def test_attention_visualizer_stats(synthetic_sample, tmp_path):
    """7. Test: Verifies AttentionVisualizer statistics and heatmap creation."""
    _, sample_tensor = synthetic_sample
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "attn")

    res = AttentionVisualizer.extract_and_plot_attention(model, sample_tensor, output_dir=out_dir, device="cpu")
    assert "statistics" in res
    assert "entropy" in res["statistics"]
    assert os.path.exists(res["heatmap_path"])


# --- AEGIS EXPLAINER TESTS ---

def test_aegis_explainer_load_model(trained_checkpoint_path):
    """8. Test: Verifies AegisExplainer model loading from checkpoint."""
    explainer = AegisExplainer(device="cpu")
    model = explainer.load_model(trained_checkpoint_path)
    assert isinstance(model, AegisQuantumAI)


def test_aegis_explainer_explain_all(synthetic_sample, tmp_path):
    """9. Test: Verifies AegisExplainer explain method='all'."""
    sample_np, _ = synthetic_sample
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "exp_all")

    explainer = AegisExplainer(model=model, device="cpu")
    res = explainer.explain(sample_np, method="all", output_dir=out_dir)

    assert "prediction" in res
    assert "saliency" in res
    assert "attention" in res
    assert "generated_reports" in res
    assert os.path.exists(res["generated_reports"]["explanation_report_md"])


def test_aegis_explainer_method_routing(synthetic_sample, tmp_path):
    """10. Test: Verifies AegisExplainer explain method='saliency' routing."""
    sample_np, _ = synthetic_sample
    model = AegisQuantumAI(input_dim=40, num_classes=5)
    out_dir = str(tmp_path / "exp_sal")

    explainer = AegisExplainer(model=model, device="cpu")
    res = explainer.explain(sample_np, method="saliency", output_dir=out_dir)

    assert "saliency" in res
    assert "shap_explanation" not in res


# --- REPORT GENERATOR TESTS ---

def test_explanation_report_generator_markdown(tmp_path):
    """11. Test: Verifies ExplanationReportGenerator generates explanation_report.md."""
    out_dir = str(tmp_path / "reports")
    results = {
        "prediction": {"predicted_label": "Class_0", "confidence": 0.95},
        "feature_importance": {"top_10_features": [("f0", 0.8), ("f1", 0.2)]},
    }

    paths = ExplanationReportGenerator.generate_all_reports(results, output_dir=out_dir)
    assert os.path.exists(paths["explanation_report_md"])
    assert os.path.exists(paths["explanation_report_json"])


# --- BATCH & FEATURE DIMENSION EDGE CASES ---

def test_batch_explanation_different_dimensions(tmp_path):
    """12-14. Test: Verifies explanation pipeline with different feature dimensions (e.g. 20, 60)."""
    out_dir = str(tmp_path / "dim_test")

    for dim in (20, 60):
        model = AegisQuantumAI(input_dim=dim, num_classes=3)
        sample = np.random.randn(1, dim).astype(np.float32)

        explainer = AegisExplainer(model=model, device="cpu")
        res = explainer.explain(sample, method="saliency", output_dir=out_dir)
        assert res["prediction"]["confidence"] > 0.0


def test_unloaded_model_error():
    """15. Test: Verifies error handling when explain is called without loading a model."""
    explainer = AegisExplainer(device="cpu")
    with pytest.raises(ValueError):
        explainer.explain(np.zeros((1, 10)))


def test_full_xai_pipeline_end_to_end(trained_checkpoint_path, synthetic_sample, tmp_path):
    """
    16. Complete Integration Test:
        Checkpoint Loading
            ↓
        AegisExplainer Instance
            ↓
        Multi-Method Explanation (SHAP, LIME, Saliency, Attention)
            ↓
        Artifact Export (JSON, MD, CSV, TXT, HTML).
    """
    sample_np, _ = synthetic_sample
    out_dir = str(tmp_path / "full_e2e_xai")

    explainer = AegisExplainer(device="cpu")
    explainer.load_model(trained_checkpoint_path)

    res = explainer.explain(
        x=sample_np,
        background_data=np.random.randn(20, 40).astype(np.float32),
        method="all",
        output_dir=out_dir,
    )

    assert os.path.exists(os.path.join(out_dir, "explanation_report.json"))
    assert os.path.exists(os.path.join(out_dir, "explanation_report.md"))
    assert os.path.exists(os.path.join(out_dir, "feature_importance.csv"))
    assert os.path.exists(os.path.join(out_dir, "prediction_explanation.txt"))
    assert os.path.exists(os.path.join(out_dir, "summary.html"))
