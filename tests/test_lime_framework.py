"""
Comprehensive PyTorch Unit & Integration Tests for Task 7.3 — LIME Integration Framework.

Tests LIMEConfig, NeighborhoodGenerator, InterpretableSurrogateModel, LIMEModelWrapper,
LIMEEngine, LIMEExplainer, LIMEVisualizer, LIMEStatistics, LIMEReportGenerator, LIMECache,
LIMEUtils, and Framework Integrations.
"""

import os
import json
import tempfile
import time
import pytest
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.explainability.lime import (
    LIMEConfig,
    LIMEExplainer,
    LIMEEngine,
    NeighborhoodGenerator,
    InterpretableSurrogateModel,
    LIMEModelWrapper,
    LIMEVisualizer,
    LIMEStatistics,
    LIMEReportGenerator,
    LIMECache,
    LIMEUtils,
)
from app.explainability import (
    ExplanationResult,
    ExplanationRegistry,
    ExplanationEngine,
    VisualizationMetadata,
    set_seed,
)
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.experiment.experiment_manager import AegisExperimentManager


# Dummy Classifier Fixtures
class DummyNeuralNet(nn.Module):
    def __init__(self, in_features=10, num_classes=2):
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, x, return_probabilities=False):
        logits = self.linear(x)
        probs = torch.softmax(logits, dim=-1)
        if return_probabilities:
            return logits, probs
        return logits


@pytest.fixture
def dummy_model():
    set_seed(42)
    return DummyNeuralNet(in_features=10, num_classes=2)


@pytest.fixture
def synthetic_data():
    set_seed(42)
    instance = np.random.randn(1, 10).astype(np.float32)
    labels = np.random.randint(0, 2, size=50)
    return instance, labels


# -----------------------------------------------------------------------------
# GROUP 1: LIMEConfig Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_lime_config_defaults():
    """1. Test default parameters of LIMEConfig."""
    cfg = LIMEConfig()
    assert cfg.neighborhood_size == 500
    assert cfg.sampling_strategy == "gaussian"
    assert cfg.validate() is True


def test_lime_config_invalid_sampling():
    """2. Test LIMEConfig validation raises error for invalid sampling_strategy."""
    cfg = LIMEConfig(sampling_strategy="invalid_strat")
    with pytest.raises(ValueError):
        cfg.validate()


def test_lime_config_invalid_selection():
    """3. Test LIMEConfig validation raises error for invalid feature_selection_strategy."""
    cfg = LIMEConfig(feature_selection_strategy="invalid_select")
    with pytest.raises(ValueError):
        cfg.validate()


def test_lime_config_dict_roundtrip():
    """4. Test LIMEConfig to_dict and from_dict roundtrip."""
    cfg = LIMEConfig(neighborhood_size=100, random_seed=99)
    d = cfg.to_dict()
    cfg2 = LIMEConfig.from_dict(d)
    assert cfg2.neighborhood_size == 100
    assert cfg2.random_seed == 99


def test_lime_config_json_roundtrip():
    """5. Test LIMEConfig to_json and from_json roundtrip."""
    cfg = LIMEConfig(sampling_strategy="uniform", top_k_features=5)
    json_str = cfg.to_json()
    cfg2 = LIMEConfig.from_json(json_str)
    assert cfg2.sampling_strategy == "uniform"
    assert cfg2.top_k_features == 5


# -----------------------------------------------------------------------------
# GROUP 2: NeighborhoodGenerator Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_neighborhood_generator_gaussian(synthetic_data):
    """6. Test NeighborhoodGenerator Gaussian perturbation strategy."""
    instance, _ = synthetic_data
    neigh = NeighborhoodGenerator.generate_neighborhood(instance, num_samples=100, strategy="gaussian")
    assert neigh.shape == (100, 10)
    assert np.allclose(neigh[0], instance.flatten())


def test_neighborhood_generator_uniform(synthetic_data):
    """7. Test NeighborhoodGenerator Uniform perturbation strategy."""
    instance, _ = synthetic_data
    neigh = NeighborhoodGenerator.generate_neighborhood(instance, num_samples=50, strategy="uniform")
    assert neigh.shape == (50, 10)


def test_neighborhood_generator_stratified(synthetic_data):
    """8. Test NeighborhoodGenerator Stratified perturbation strategy."""
    instance, _ = synthetic_data
    neigh = NeighborhoodGenerator.generate_neighborhood(instance, num_samples=60, strategy="stratified")
    assert neigh.shape == (60, 10)


def test_neighborhood_generator_euclidean_weights(synthetic_data):
    """9. Test NeighborhoodGenerator compute_kernel_weights Euclidean."""
    instance, _ = synthetic_data
    neigh = NeighborhoodGenerator.generate_neighborhood(instance, num_samples=20)
    dists, weights = NeighborhoodGenerator.compute_kernel_weights(instance, neigh, distance_metric="euclidean")
    assert len(dists) == 20
    assert weights[0] == pytest.approx(1.0, abs=1e-4)


def test_neighborhood_generator_cosine_weights(synthetic_data):
    """10. Test NeighborhoodGenerator compute_kernel_weights Cosine distance."""
    instance, _ = synthetic_data
    neigh = NeighborhoodGenerator.generate_neighborhood(instance, num_samples=20)
    dists, weights = NeighborhoodGenerator.compute_kernel_weights(instance, neigh, distance_metric="cosine")
    assert len(dists) == 20
    assert dists[0] == pytest.approx(0.0, abs=1e-4)


def test_neighborhood_generator_manhattan_weights(synthetic_data):
    """11. Test NeighborhoodGenerator compute_kernel_weights Manhattan distance."""
    instance, _ = synthetic_data
    neigh = NeighborhoodGenerator.generate_neighborhood(instance, num_samples=20)
    dists, weights = NeighborhoodGenerator.compute_kernel_weights(instance, neigh, distance_metric="manhattan")
    assert len(dists) == 20


# -----------------------------------------------------------------------------
# GROUP 3: InterpretableSurrogateModel Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_surrogate_model_ridge_fit():
    """12. Test InterpretableSurrogateModel Ridge regression fit."""
    x = np.random.randn(50, 5)
    y = 2.0 * x[:, 0] - 1.5 * x[:, 1] + np.random.randn(50) * 0.1
    surrogate = InterpretableSurrogateModel(model_type="ridge", alpha=1.0)
    surrogate.fit(x, y)

    assert surrogate.coefficients_ is not None
    assert len(surrogate.coefficients_) == 5
    assert surrogate.r2_score_ >= 0.5


def test_surrogate_model_linear_fit():
    """13. Test InterpretableSurrogateModel Linear regression fit."""
    x = np.random.randn(40, 4)
    y = np.dot(x, np.array([1, 2, 3, 4]))
    surrogate = InterpretableSurrogateModel(model_type="linear")
    surrogate.fit(x, y)

    assert surrogate.r2_score_ >= 0.90


def test_surrogate_model_lasso_fit():
    """14. Test InterpretableSurrogateModel Lasso regression fit."""
    x = np.random.randn(30, 4)
    y = 3.0 * x[:, 0]
    surrogate = InterpretableSurrogateModel(model_type="lasso", alpha=0.1)
    surrogate.fit(x, y)

    assert len(surrogate.coefficients_) == 4


def test_surrogate_model_predict():
    """15. Test InterpretableSurrogateModel predict method."""
    x = np.random.randn(20, 3)
    y = x[:, 0] + 2.0
    surrogate = InterpretableSurrogateModel()
    surrogate.fit(x, y)

    preds = surrogate.predict(x)
    assert len(preds) == 20


def test_surrogate_model_feature_importance():
    """16. Test InterpretableSurrogateModel get_feature_importance dictionary."""
    x = np.random.randn(20, 3)
    y = x[:, 0]
    surrogate = InterpretableSurrogateModel()
    surrogate.fit(x, y)

    imp = surrogate.get_feature_importance(feature_names=["a", "b", "c"])
    assert "a" in imp
    assert len(imp) == 3


def test_surrogate_model_unfit_error():
    """17. Test InterpretableSurrogateModel raises error if predict called before fit."""
    surrogate = InterpretableSurrogateModel()
    with pytest.raises(RuntimeError):
        surrogate.predict(np.zeros((10, 3)))


# -----------------------------------------------------------------------------
# GROUP 4: LIMEModelWrapper Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_wrapper_pytorch_nn(dummy_model, synthetic_data):
    """18. Test LIMEModelWrapper with standard PyTorch nn.Module."""
    instance, _ = synthetic_data
    wrapper = LIMEModelWrapper(dummy_model)
    probs = wrapper.predict_proba(instance)
    assert probs.shape == (1, 2)
    assert abs(np.sum(probs) - 1.0) < 1e-4


def test_wrapper_predict_labels(dummy_model, synthetic_data):
    """19. Test LIMEModelWrapper predict returning discrete labels."""
    instance, _ = synthetic_data
    wrapper = LIMEModelWrapper(dummy_model)
    preds = wrapper.predict(instance)
    assert len(preds) == 1
    assert preds[0] in (0, 1)


def test_wrapper_target_class(dummy_model, synthetic_data):
    """20. Test LIMEModelWrapper get_predict_fn with target_class parameter."""
    instance, _ = synthetic_data
    wrapper = LIMEModelWrapper(dummy_model, target_class=1)
    predict_fn = wrapper.get_predict_fn()
    res = predict_fn(instance)
    assert res.ndim == 1


def test_wrapper_callable_function(synthetic_data):
    """21. Test LIMEModelWrapper with custom callable function."""
    instance, _ = synthetic_data
    custom_fn = lambda x: np.column_stack([np.ones(len(x)) * 0.4, np.ones(len(x)) * 0.6])
    wrapper = LIMEModelWrapper(custom_fn)
    probs = wrapper.predict_proba(instance)
    assert probs[0, 1] == 0.6


def test_wrapper_aegis_quantum_ai(synthetic_data):
    """22. Test LIMEModelWrapper with AegisQuantumAI model."""
    instance, _ = synthetic_data
    model = AegisQuantumAI(input_dim=10, num_classes=3)
    wrapper = LIMEModelWrapper(model)
    probs = wrapper.predict_proba(instance)
    assert probs.shape == (1, 3)


# -----------------------------------------------------------------------------
# GROUP 5: LIMEEngine Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_engine_compute_explanation(dummy_model, synthetic_data):
    """23. Test LIMEEngine compute_explanation for single instance."""
    instance, _ = synthetic_data
    engine = LIMEEngine()
    result = engine.compute_explanation(dummy_model, instance)

    assert isinstance(result, ExplanationResult)
    assert result.confidence >= 0.0
    assert "lime" in result.explanation_method
    assert len(result.feature_importance) == 10


def test_engine_caching_behavior(dummy_model, synthetic_data):
    """24. Test LIMEEngine caching capability."""
    instance, _ = synthetic_data
    cache = LIMECache(disk_dir=None)
    cfg = LIMEConfig(cache_enabled=True)
    engine = LIMEEngine(config=cfg, cache=cache)

    res1 = engine.compute_explanation(dummy_model, instance)
    res2 = engine.compute_explanation(dummy_model, instance)

    assert cache.hits == 1
    assert res1.confidence == res2.confidence


def test_engine_sampling_strategies(dummy_model, synthetic_data):
    """25. Test LIMEEngine with uniform sampling strategy."""
    instance, _ = synthetic_data
    cfg = LIMEConfig(sampling_strategy="uniform", neighborhood_size=100)
    engine = LIMEEngine(config=cfg)

    res = engine.compute_explanation(dummy_model, instance)
    assert "lime_uniform" in res.explanation_method


def test_engine_metadata_attachment(dummy_model, synthetic_data):
    """26. Test LIMEEngine metadata propagation into ExplanationResult."""
    instance, _ = synthetic_data
    engine = LIMEEngine()
    meta = {"experiment_id": "EXP_LIME_01", "dataset_version": "v2.0"}

    res = engine.compute_explanation(dummy_model, instance, metadata=meta)
    assert res.experiment_id == "EXP_LIME_01"
    assert res.dataset_version == "v2.0"
    assert "r2_score" in res.metadata


def test_engine_top_k_features(dummy_model, synthetic_data):
    """27. Test LIMEEngine top_k_features limit."""
    instance, _ = synthetic_data
    cfg = LIMEConfig(top_k_features=4)
    engine = LIMEEngine(config=cfg)

    res = engine.compute_explanation(dummy_model, instance, config=cfg)
    assert len(res.top_features) == 4


def test_engine_r2_fidelity_attached(dummy_model, synthetic_data):
    """28. Test LIMEEngine attaches local R2 score into lime_explanation dictionary."""
    instance, _ = synthetic_data
    engine = LIMEEngine()
    res = engine.compute_explanation(dummy_model, instance)

    assert "r2_score" in res.lime_explanation
    assert res.lime_explanation["r2_score"] >= 0.0


# -----------------------------------------------------------------------------
# GROUP 6: LIMEExplainer Interface Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_explainer_explain_prediction(dummy_model, synthetic_data, tmp_path):
    """29. Test LIMEExplainer explain_prediction with output exports."""
    instance, _ = synthetic_data
    out_dir = str(tmp_path / "lime_pred")
    explainer = LIMEExplainer(model=dummy_model)

    res = explainer.explain_prediction(instance, output_dir=out_dir)
    assert isinstance(res, ExplanationResult)
    assert os.path.exists(res.generated_reports["lime_report_json"])


def test_explainer_explain_batch(dummy_model, tmp_path):
    """30. Test LIMEExplainer explain_batch on matrix input."""
    batch_data = np.random.randn(4, 10).astype(np.float32)
    explainer = LIMEExplainer(model=dummy_model)

    results = explainer.explain_batch(batch_data)
    assert len(results) == 4
    assert all(isinstance(r, ExplanationResult) for r in results)


def test_explainer_explain_dataloader(dummy_model):
    """31. Test LIMEExplainer explain_batch on DataLoader."""
    data = np.random.randn(6, 10).astype(np.float32)
    dataset = TensorDataset(torch.tensor(data))
    loader = DataLoader(dataset, batch_size=3)

    explainer = LIMEExplainer(model=dummy_model)
    results = explainer.explain_batch(loader)
    assert len(results) == 6


def test_explainer_explain_dataset(dummy_model):
    """32. Test LIMEExplainer explain_dataset alias."""
    data = np.random.randn(2, 10).astype(np.float32)
    explainer = LIMEExplainer(model=dummy_model)
    results = explainer.explain_dataset(data)
    assert len(results) == 2


def test_explainer_explain_model(dummy_model):
    """33. Test LIMEExplainer explain_model global aggregated explanation."""
    data = np.random.randn(5, 10).astype(np.float32)
    explainer = LIMEExplainer(model=dummy_model)

    res = explainer.explain_model(data)
    assert res.prediction == "lime_global_aggregated"
    assert len(res.feature_importance) == 10


def test_explainer_explain_experiment(dummy_model):
    """34. Test LIMEExplainer explain_experiment attaches experiment ID."""
    data = np.random.randn(3, 10).astype(np.float32)
    explainer = LIMEExplainer(model=dummy_model)

    res = explainer.explain_experiment("EXP_TEST_LIME", data)
    assert res.experiment_id == "EXP_TEST_LIME"


# -----------------------------------------------------------------------------
# GROUP 7: LIMEStatistics Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_statistics_compute_summary():
    """35. Test LIMEStatistics compute_lime_statistics."""
    lime_matrix = np.random.randn(20, 10).astype(np.float32)
    stats = LIMEStatistics.compute_lime_statistics(lime_matrix, r2_score=0.88)

    assert stats["num_samples"] == 20
    assert stats["num_features"] == 10
    assert stats["local_r2_fidelity"] == 0.88
    assert "mean_abs_lime" in stats
    assert "sparsity" in stats


def test_statistics_top_k_agreement():
    """36. Test LIMEStatistics compute_top_k_agreement."""
    s1 = {"f0": 0.9, "f1": 0.8, "f2": 0.1}
    s2 = {"f0": 0.95, "f1": 0.7, "f2": 0.05}
    agreement = LIMEStatistics.compute_top_k_agreement(s1, s2, top_k=2)
    assert agreement == 1.0


def test_statistics_ranking_consistency():
    """37. Test LIMEStatistics ranking consistency over samples."""
    matrix = np.random.randn(30, 8)
    stats = LIMEStatistics.compute_lime_statistics(matrix)
    assert "ranking_consistency_spearman" in stats


def test_statistics_entropy_and_sparsity():
    """38. Test LIMEStatistics entropy and sparsity calculations."""
    sparse_vals = {"f0": 5.0, "f1": 0.0, "f2": 0.0, "f3": 0.0}
    stats = LIMEStatistics.compute_lime_statistics(sparse_vals)
    assert stats["sparsity"] >= 0.75


def test_statistics_empty_lime_input():
    """39. Test LIMEStatistics with empty dict."""
    stats = LIMEStatistics.compute_lime_statistics({})
    assert stats["count"] == 0


def test_statistics_dict_input():
    """40. Test LIMEStatistics with dictionary input."""
    d = {"feat_0": 0.5, "feat_1": -0.3}
    stats = LIMEStatistics.compute_lime_statistics(d)
    assert stats["num_features"] == 2


# -----------------------------------------------------------------------------
# GROUP 8: LIMECache Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_cache_put_and_get():
    """41. Test LIMECache put and get."""
    cache = LIMECache(disk_dir=None)
    data = {"lime_values": np.array([0.1, 0.2]), "confidence": 0.9}
    cache.put("k1", data)

    retrieved = cache.get("k1")
    assert retrieved is not None
    assert retrieved["confidence"] == 0.9


def test_cache_invalidation():
    """42. Test LIMECache invalidate_key."""
    cache = LIMECache(disk_dir=None)
    cache.put("k_inv", {"val": 1})
    assert cache.invalidate_key("k_inv") is True
    assert cache.get("k_inv") is None


def test_cache_disk_persistence(tmp_path):
    """43. Test LIMECache disk persistence."""
    c_dir = str(tmp_path / "lime_cache")
    cache = LIMECache(disk_dir=c_dir, use_compression=True)

    cache.put("disk_k", {"confidence": 0.88})
    assert os.path.exists(os.path.join(c_dir, "disk_k.json.gz"))

    cache2 = LIMECache(disk_dir=c_dir, use_compression=True)
    res = cache2.get("disk_k")
    assert res is not None
    assert res["confidence"] == 0.88


def test_cache_clear(tmp_path):
    """44. Test LIMECache clear method."""
    c_dir = str(tmp_path / "lime_clear")
    cache = LIMECache(disk_dir=c_dir)
    cache.put("k_clear", {"a": 1})
    cache.clear()

    assert cache.get("k_clear") is None
    assert len(os.listdir(c_dir)) == 0


def test_cache_statistics():
    """45. Test LIMECache get_statistics."""
    cache = LIMECache(disk_dir=None)
    cache.get("missing")
    cache.put("k1", {"val": 1})
    cache.get("k1")

    stats = cache.get_statistics()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_ratio"] == 0.5


# -----------------------------------------------------------------------------
# GROUP 9: LIMEReportGenerator Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_report_generator_all_reports(tmp_path):
    """46. Test LIMEReportGenerator generate_all_reports."""
    out_dir = str(tmp_path / "reports")
    res = ExplanationResult(
        confidence=0.92,
        feature_importance={"f0": 0.7, "f1": -0.3},
        top_features=[("f0", 0.7), ("f1", -0.3)],
    )

    reports = LIMEReportGenerator.generate_all_reports(res, output_dir=out_dir)

    assert os.path.exists(reports["lime_report_json"])
    assert os.path.exists(reports["lime_importance_csv"])
    assert os.path.exists(reports["lime_report_md"])
    assert os.path.exists(reports["lime_report_html"])
    assert os.path.exists(reports["lime_table_tex"])


def test_report_generator_latex_table(tmp_path):
    """47. Test LIMEReportGenerator export_latex format."""
    tex_path = str(tmp_path / "table.tex")
    res = ExplanationResult(top_features=[("feature_a", 0.8), ("feature_b", -0.2)])

    LIMEReportGenerator.export_latex(res, tex_path)
    assert os.path.exists(tex_path)

    with open(tex_path, "r") as f:
        content = f.read()
    assert "\\begin{table}" in content
    assert "feature\\_a" in content


def test_report_generator_json_export(tmp_path):
    """48. Test LIMEReportGenerator export_json content."""
    json_path = str(tmp_path / "rep.json")
    res = ExplanationResult(confidence=0.95)
    cfg = LIMEConfig()

    LIMEReportGenerator.export_json(res, {}, cfg, json_path)
    with open(json_path, "r") as f:
        data = json.load(f)
    assert "explanation_result" in data
    assert "config" in data


def test_report_generator_markdown_export(tmp_path):
    """49. Test LIMEReportGenerator export_markdown content."""
    md_path = str(tmp_path / "rep.md")
    res = ExplanationResult(confidence=0.91, top_features=[("f0", 0.9)])
    cfg = LIMEConfig()

    LIMEReportGenerator.export_markdown(res, {}, cfg, md_path)
    with open(md_path, "r") as f:
        text = f.read()
    assert "# LIME Explanation Report" in text
    assert "`f0`" in text


def test_report_generator_html_export(tmp_path):
    """50. Test LIMEReportGenerator export_html content."""
    html_path = str(tmp_path / "rep.html")
    res = ExplanationResult(confidence=0.89, top_features=[("f0", 0.9)])
    cfg = LIMEConfig()

    LIMEReportGenerator.export_html(res, {}, cfg, html_path)
    with open(html_path, "r") as f:
        html = f.read()
    assert "<html>" in html
    assert "<code>f0</code>" in html


# -----------------------------------------------------------------------------
# GROUP 10: LIMEVisualizer Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_visualizer_bar_plot(tmp_path):
    """51. Test LIMEVisualizer plot_bar."""
    save_path = str(tmp_path / "bar.png")
    coeffs = {"f0": 0.8, "f1": -0.4, "f2": 0.2}

    res_path = LIMEVisualizer.plot_bar(coeffs, save_path=save_path)
    assert os.path.exists(res_path)


def test_visualizer_coefficients_plot(tmp_path):
    """52. Test LIMEVisualizer plot_coefficients."""
    save_path = str(tmp_path / "coeff.png")
    coeffs = {"f0": 0.8, "f1": -0.4}

    res_path = LIMEVisualizer.plot_coefficients(coeffs, save_path=save_path)
    assert os.path.exists(res_path)


def test_visualizer_neighborhood_plot(tmp_path):
    """53. Test LIMEVisualizer plot_neighborhood."""
    save_path = str(tmp_path / "neigh.png")
    dists = np.random.uniform(0.1, 2.0, 50)
    wts = np.exp(-(dists ** 2))

    res_path = LIMEVisualizer.plot_neighborhood(dists, wts, save_path=save_path)
    assert os.path.exists(res_path)


def test_visualizer_generate_all_plots(tmp_path):
    """54. Test LIMEVisualizer generate_all_plots."""
    out_dir = str(tmp_path / "all_lime_plots")
    coeffs = {"f0": 0.8, "f1": -0.4}
    dists = np.random.uniform(0.1, 2.0, 20)
    wts = np.exp(-(dists ** 2))

    plots = LIMEVisualizer.generate_all_plots(coeffs, dists, wts, output_dir=out_dir)
    assert os.path.exists(plots["lime_bar"])
    assert os.path.exists(plots["lime_coefficients"])
    assert os.path.exists(plots["lime_neighborhood"])


def test_visualizer_with_metadata_preset(tmp_path):
    """55. Test LIMEVisualizer with custom VisualizationMetadata."""
    save_path = str(tmp_path / "custom_bar.png")
    meta = VisualizationMetadata.ieee_preset("IEEE LIME Attributions")
    coeffs = {"f0": 0.5, "f1": 0.2}

    res_path = LIMEVisualizer.plot_bar(coeffs, save_path=save_path, viz_meta=meta)
    assert os.path.exists(res_path)


# -----------------------------------------------------------------------------
# GROUP 11: ExplanationRegistry Integration Tests (3 Tests)
# -----------------------------------------------------------------------------

def test_registry_lime_lookup():
    """56. Test ExplanationRegistry lookup for LIME explainer."""
    explainer_cls = ExplanationRegistry.lookup("lime")
    assert explainer_cls == LIMEExplainer


def test_registry_lime_aliases():
    """57. Test ExplanationRegistry lookup via LIME aliases."""
    for alias in ["lime_tabular", "surrogate", "local_surrogate"]:
        target = ExplanationRegistry.lookup(alias)
        assert target == LIMEExplainer


def test_explanation_engine_integration(dummy_model, synthetic_data):
    """58. Test ExplanationEngine dispatching to registered LIME explainer."""
    instance, _ = synthetic_data
    engine = ExplanationEngine()
    result = engine.explain_prediction(dummy_model, instance, method="lime")

    assert isinstance(result, ExplanationResult)
    assert "lime" in result.explanation_method


# -----------------------------------------------------------------------------
# GROUP 12: End-to-End Workflow & Error Handling Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_full_lime_end_to_end_lifecycle(synthetic_data, tmp_path):
    """
    59. Complete Integration Test:
        Instance Perturbation & Distance Weighting
            ↓
        AegisQuantumAI Prediction Function
            ↓
        Weighted Surrogate Regression Fitting
            ↓
        LIME Statistics & R2 Local Fidelity
            ↓
        Publication Plots Generation
            ↓
        Multi-Format Report Export (JSON, CSV, MD, HTML, TeX).
    """
    instance, labels = synthetic_data
    out_dir = str(tmp_path / "full_lime_e2e")

    model = AegisQuantumAI(input_dim=10, num_classes=2)
    cfg = LIMEConfig(
        output_dir=out_dir,
        neighborhood_size=100,
        sampling_strategy="gaussian",
        export_formats=["json", "csv", "markdown", "html"],
    )

    explainer = LIMEExplainer(model=model, config=cfg)
    result = explainer.explain_prediction(instance, output_dir=out_dir)

    assert os.path.exists(os.path.join(out_dir, "lime_bar.png"))
    assert os.path.exists(os.path.join(out_dir, "lime_coefficients.png"))
    assert os.path.exists(os.path.join(out_dir, "lime_neighborhood.png"))
    assert os.path.exists(os.path.join(out_dir, "lime_report.json"))
    assert os.path.exists(os.path.join(out_dir, "lime_importance.csv"))
    assert os.path.exists(os.path.join(out_dir, "lime_report.md"))
    assert os.path.exists(os.path.join(out_dir, "lime_report.html"))
    assert os.path.exists(os.path.join(out_dir, "lime_table.tex"))


def test_lime_unloaded_model_error():
    """60. Test LIMEExplainer raises error when model is None."""
    explainer = LIMEExplainer()
    with pytest.raises(ValueError):
        explainer.explain_prediction(np.zeros((1, 10)))


def test_lime_different_feature_dimensions(tmp_path):
    """61-62. Test LIME pipeline across different feature dimension sizes (e.g. 15, 30)."""
    for dim in (15, 30):
        out_dir = str(tmp_path / f"lime_dim_{dim}")
        model = DummyNeuralNet(in_features=dim, num_classes=2)
        sample = np.random.randn(1, dim).astype(np.float32)

        explainer = LIMEExplainer(model=model)
        res = explainer.explain_prediction(sample, output_dir=out_dir)
        assert len(res.feature_importance) == dim


def test_lime_legacy_explainer_backward_compatibility(dummy_model, synthetic_data, tmp_path):
    """63. Test legacy AegisLIMEExplainer backwards compatibility."""
    instance, _ = synthetic_data
    out_dir = str(tmp_path / "legacy_lime")
    bg = np.random.randn(20, 10).astype(np.float32)

    from app.explainability.lime_explainer import AegisLIMEExplainer
    explainer = AegisLIMEExplainer(model=dummy_model, training_data=bg)
    res = explainer.explain_instance(instance, output_dir=out_dir)

    assert "predicted_class" in res
    assert os.path.exists(res["lime_html_path"])
