"""
Comprehensive PyTorch Unit & Integration Tests for Task 7.2 — SHAP Integration Framework.

Tests SHAPConfig, SHAPBackgroundSelector, SHAPModelWrapper, SHAPEngine, SHAPExplainer,
SHAPVisualizer, SHAPStatistics, SHAPReportGenerator, SHAPCache, SHAPUtils, and Framework Integrations.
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

from app.explainability.shap import (
    SHAPConfig,
    SHAPExplainer,
    SHAPEngine,
    SHAPBackgroundSelector,
    SHAPModelWrapper,
    SHAPVisualizer,
    SHAPStatistics,
    SHAPReportGenerator,
    SHAPCache,
    SHAPUtils,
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
    bg_data = np.random.randn(50, 10).astype(np.float32)
    instance = np.random.randn(1, 10).astype(np.float32)
    labels = np.random.randint(0, 2, size=50)
    return bg_data, instance, labels


# -----------------------------------------------------------------------------
# GROUP 1: SHAPConfig Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_shap_config_defaults():
    """1. Test default parameters of SHAPConfig."""
    cfg = SHAPConfig()
    assert cfg.explainer_type == "auto"
    assert cfg.background_size == 100
    assert cfg.sampling_strategy == "kmeans"
    assert cfg.validate() is True


def test_shap_config_invalid_explainer():
    """2. Test SHAPConfig validation raises error for invalid explainer_type."""
    cfg = SHAPConfig(explainer_type="invalid_type")
    with pytest.raises(ValueError):
        cfg.validate()


def test_shap_config_invalid_strategy():
    """3. Test SHAPConfig validation raises error for invalid sampling_strategy."""
    cfg = SHAPConfig(sampling_strategy="invalid_strat")
    with pytest.raises(ValueError):
        cfg.validate()


def test_shap_config_dict_roundtrip():
    """4. Test SHAPConfig to_dict and from_dict roundtrip."""
    cfg = SHAPConfig(explainer_type="kernel", background_size=30, random_seed=99)
    d = cfg.to_dict()
    cfg2 = SHAPConfig.from_dict(d)
    assert cfg2.explainer_type == "kernel"
    assert cfg2.background_size == 30


def test_shap_config_json_roundtrip():
    """5. Test SHAPConfig to_json and from_json roundtrip."""
    cfg = SHAPConfig(explainer_type="tree", nsamples=50)
    json_str = cfg.to_json()
    cfg2 = SHAPConfig.from_json(json_str)
    assert cfg2.explainer_type == "tree"
    assert cfg2.nsamples == 50


# -----------------------------------------------------------------------------
# GROUP 2: SHAPBackgroundSelector Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_background_selector_random(synthetic_data):
    """6. Test SHAPBackgroundSelector random sampling strategy."""
    bg_data, _, _ = synthetic_data
    selected = SHAPBackgroundSelector.select_background(bg_data, strategy="random", background_size=20)
    assert selected.shape == (20, 10)


def test_background_selector_kmeans(synthetic_data):
    """7. Test SHAPBackgroundSelector k-means clustering strategy."""
    bg_data, _, _ = synthetic_data
    selected = SHAPBackgroundSelector.select_background(bg_data, strategy="kmeans", background_size=10)
    assert selected.shape == (10, 10)


def test_background_selector_stratified(synthetic_data):
    """8. Test SHAPBackgroundSelector stratified sampling strategy."""
    bg_data, _, labels = synthetic_data
    selected = SHAPBackgroundSelector.select_background(bg_data, strategy="stratified", background_size=20, labels=labels)
    assert selected.shape[0] <= 20
    assert selected.shape[1] == 10


def test_background_selector_user(synthetic_data):
    """9. Test SHAPBackgroundSelector user-provided strategy."""
    bg_data, _, _ = synthetic_data
    user_bg = bg_data[:5]
    selected = SHAPBackgroundSelector.select_background(bg_data, strategy="user", user_background=user_bg)
    assert selected.shape == (5, 10)


def test_background_selector_none_fallback():
    """10. Test SHAPBackgroundSelector fallback when data is None."""
    selected = SHAPBackgroundSelector.select_background(data=None, background_size=15)
    assert selected.shape == (15, 10)


def test_background_selector_statistics(synthetic_data):
    """11. Test SHAPBackgroundSelector compute_background_statistics."""
    bg_data, _, _ = synthetic_data
    stats = SHAPBackgroundSelector.compute_background_statistics(bg_data)
    assert stats["num_samples"] == 50
    assert stats["num_features"] == 10
    assert len(stats["mean"]) == 10


# -----------------------------------------------------------------------------
# GROUP 3: SHAPModelWrapper Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_wrapper_pytorch_nn(dummy_model, synthetic_data):
    """12. Test SHAPModelWrapper with standard PyTorch nn.Module."""
    _, instance, _ = synthetic_data
    wrapper = SHAPModelWrapper(dummy_model)
    probs = wrapper.predict_proba(instance)
    assert probs.shape == (1, 2)
    assert abs(np.sum(probs) - 1.0) < 1e-4


def test_wrapper_predict_labels(dummy_model, synthetic_data):
    """13. Test SHAPModelWrapper predict method returning class labels."""
    _, instance, _ = synthetic_data
    wrapper = SHAPModelWrapper(dummy_model)
    preds = wrapper.predict(instance)
    assert len(preds) == 1
    assert preds[0] in (0, 1)


def test_wrapper_target_class(dummy_model, synthetic_data):
    """14. Test SHAPModelWrapper get_predict_fn with target_class parameter."""
    _, instance, _ = synthetic_data
    wrapper = SHAPModelWrapper(dummy_model, target_class=1)
    predict_fn = wrapper.get_predict_fn()
    res = predict_fn(instance)
    assert res.ndim == 1


def test_wrapper_callable_function(synthetic_data):
    """15. Test SHAPModelWrapper with custom callable function."""
    _, instance, _ = synthetic_data
    custom_fn = lambda x: np.column_stack([np.ones(len(x)) * 0.3, np.ones(len(x)) * 0.7])
    wrapper = SHAPModelWrapper(custom_fn)
    probs = wrapper.predict_proba(instance)
    assert probs[0, 1] == 0.7


def test_wrapper_aegis_quantum_ai(synthetic_data):
    """16. Test SHAPModelWrapper with AegisQuantumAI model."""
    _, instance, _ = synthetic_data
    model = AegisQuantumAI(input_dim=10, num_classes=3)
    wrapper = SHAPModelWrapper(model)
    probs = wrapper.predict_proba(instance)
    assert probs.shape == (1, 3)


# -----------------------------------------------------------------------------
# GROUP 4: SHAPEngine Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_engine_compute_explanation(dummy_model, synthetic_data):
    """17. Test SHAPEngine compute_explanation for single instance."""
    bg_data, instance, _ = synthetic_data
    engine = SHAPEngine()
    result = engine.compute_explanation(dummy_model, instance, background_data=bg_data)

    assert isinstance(result, ExplanationResult)
    assert result.confidence >= 0.0
    assert "shap" in result.explanation_method
    assert len(result.feature_importance) == 10


def test_engine_fallback_computation(dummy_model, synthetic_data):
    """18. Test SHAPEngine _fallback_shap_computation."""
    bg_data, instance, _ = synthetic_data
    wrapper = SHAPModelWrapper(dummy_model)
    engine = SHAPEngine()
    shap_vals, expected_v = engine._fallback_shap_computation(wrapper, instance, bg_data)

    assert shap_vals.shape == (1, 10)
    assert isinstance(expected_v, float)


def test_engine_caching_behavior(dummy_model, synthetic_data):
    """19. Test SHAPEngine caching capability."""
    bg_data, instance, _ = synthetic_data
    cache = SHAPCache(disk_dir=None)
    cfg = SHAPConfig(cache_enabled=True)
    engine = SHAPEngine(config=cfg, cache=cache)

    res1 = engine.compute_explanation(dummy_model, instance, background_data=bg_data)
    res2 = engine.compute_explanation(dummy_model, instance, background_data=bg_data)

    assert cache.hits == 1
    assert res1.confidence == res2.confidence


def test_engine_absolute_values(dummy_model, synthetic_data):
    """20. Test SHAPEngine absolute_values parameter configuration."""
    bg_data, instance, _ = synthetic_data
    cfg = SHAPConfig(absolute_values=True)
    engine = SHAPEngine(config=cfg)

    res = engine.compute_explanation(dummy_model, instance, background_data=bg_data)
    for val in res.feature_importance.values():
        assert val >= 0.0


def test_engine_normalization(dummy_model, synthetic_data):
    """21. Test SHAPEngine normalize_values parameter configuration."""
    bg_data, instance, _ = synthetic_data
    cfg = SHAPConfig(normalize_values=True)
    engine = SHAPEngine(config=cfg)

    res = engine.compute_explanation(dummy_model, instance, background_data=bg_data)
    sum_norm = sum(res.normalized_importance.values())
    assert abs(sum_norm - 1.0) < 1e-3


def test_engine_metadata_attachment(dummy_model, synthetic_data):
    """22. Test SHAPEngine metadata propagation into ExplanationResult."""
    bg_data, instance, _ = synthetic_data
    engine = SHAPEngine()
    meta = {"experiment_id": "EXP_SHAP_01", "dataset_version": "v2.0"}

    res = engine.compute_explanation(dummy_model, instance, background_data=bg_data, metadata=meta)
    assert res.experiment_id == "EXP_SHAP_01"
    assert res.dataset_version == "v2.0"


# -----------------------------------------------------------------------------
# GROUP 5: SHAPExplainer Interface Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_explainer_explain_prediction(dummy_model, synthetic_data, tmp_path):
    """23. Test SHAPExplainer explain_prediction with output exports."""
    bg_data, instance, _ = synthetic_data
    out_dir = str(tmp_path / "shap_pred")
    explainer = SHAPExplainer(model=dummy_model, background_data=bg_data)

    res = explainer.explain_prediction(instance, output_dir=out_dir)
    assert isinstance(res, ExplanationResult)
    assert os.path.exists(res.generated_reports["shap_report_json"])


def test_explainer_explain_batch(dummy_model, synthetic_data):
    """24. Test SHAPExplainer explain_batch on matrix input."""
    bg_data, _, _ = synthetic_data
    batch_data = bg_data[:4]
    explainer = SHAPExplainer(model=dummy_model, background_data=bg_data)

    results = explainer.explain_batch(batch_data)
    assert len(results) == 4
    assert all(isinstance(r, ExplanationResult) for r in results)


def test_explainer_explain_dataloader(dummy_model, synthetic_data):
    """25. Test SHAPExplainer explain_batch on DataLoader."""
    bg_data, _, _ = synthetic_data
    dataset = TensorDataset(torch.tensor(bg_data[:6]))
    loader = DataLoader(dataset, batch_size=3)

    explainer = SHAPExplainer(model=dummy_model, background_data=bg_data)
    results = explainer.explain_batch(loader)
    assert len(results) == 6


def test_explainer_explain_dataset(dummy_model, synthetic_data):
    """26. Test SHAPExplainer explain_dataset alias."""
    bg_data, _, _ = synthetic_data
    explainer = SHAPExplainer(model=dummy_model, background_data=bg_data)
    results = explainer.explain_dataset(bg_data[:2])
    assert len(results) == 2


def test_explainer_explain_model(dummy_model, synthetic_data):
    """27. Test SHAPExplainer explain_model global aggregated explanation."""
    bg_data, _, _ = synthetic_data
    explainer = SHAPExplainer(model=dummy_model, background_data=bg_data)

    res = explainer.explain_model(bg_data[:5])
    assert res.prediction == "shap_global_aggregated"
    assert len(res.feature_importance) == 10


def test_explainer_explain_experiment(dummy_model, synthetic_data):
    """28. Test SHAPExplainer explain_experiment attaches experiment ID."""
    bg_data, _, _ = synthetic_data
    explainer = SHAPExplainer(model=dummy_model, background_data=bg_data)

    res = explainer.explain_experiment("EXP_TEST_SHAP", bg_data[:3])
    assert res.experiment_id == "EXP_TEST_SHAP"


# -----------------------------------------------------------------------------
# GROUP 6: SHAPStatistics Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_statistics_compute_summary():
    """29. Test SHAPStatistics compute_shap_statistics."""
    shap_matrix = np.random.randn(20, 10).astype(np.float32)
    stats = SHAPStatistics.compute_shap_statistics(shap_matrix)

    assert stats["num_samples"] == 20
    assert stats["num_features"] == 10
    assert "mean_abs_shap" in stats
    assert "overall_feature_stability" in stats
    assert "sparsity" in stats


def test_statistics_top_k_agreement():
    """30. Test SHAPStatistics compute_top_k_agreement."""
    s1 = np.random.randn(10, 5)
    s2 = s1.copy()
    agreement = SHAPStatistics.compute_top_k_agreement(s1, s2, top_k=3)
    assert agreement == 1.0


def test_statistics_ranking_consistency():
    """31. Test SHAPStatistics ranking consistency over samples."""
    shap_matrix = np.random.randn(30, 8)
    stats = SHAPStatistics.compute_shap_statistics(shap_matrix)
    assert "ranking_consistency_spearman" in stats


def test_statistics_entropy_and_sparsity():
    """32. Test SHAPStatistics entropy and sparsity calculations."""
    sparse_shap = np.zeros((10, 10))
    sparse_shap[:, 0] = 5.0

    stats = SHAPStatistics.compute_shap_statistics(sparse_shap)
    assert stats["sparsity"] >= 0.8
    assert stats["entropy"] < 1.0


def test_statistics_empty_shap_input():
    """33. Test SHAPStatistics with empty array."""
    stats = SHAPStatistics.compute_shap_statistics(np.array([]))
    assert stats["count"] == 0


def test_statistics_list_shap_values():
    """34. Test SHAPStatistics with list of SHAP value matrices."""
    s_list = [np.random.randn(5, 10), np.random.randn(5, 10)]
    stats = SHAPStatistics.compute_shap_statistics(s_list)
    assert stats["num_features"] == 10


# -----------------------------------------------------------------------------
# GROUP 7: SHAPCache Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_cache_put_and_get():
    """35. Test SHAPCache put and get."""
    cache = SHAPCache(disk_dir=None)
    data = {"shap_values": np.array([0.1, 0.2]), "confidence": 0.9}
    cache.put("k1", data)

    retrieved = cache.get("k1")
    assert retrieved is not None
    assert retrieved["confidence"] == 0.9


def test_cache_invalidation():
    """36. Test SHAPCache invalidate_key."""
    cache = SHAPCache(disk_dir=None)
    cache.put("k_inv", {"val": 1})
    assert cache.invalidate_key("k_inv") is True
    assert cache.get("k_inv") is None


def test_cache_disk_persistence(tmp_path):
    """37. Test SHAPCache disk persistence."""
    c_dir = str(tmp_path / "shap_cache")
    cache = SHAPCache(disk_dir=c_dir, use_compression=True)

    cache.put("disk_k", {"confidence": 0.88})
    assert os.path.exists(os.path.join(c_dir, "disk_k.json.gz"))

    cache2 = SHAPCache(disk_dir=c_dir, use_compression=True)
    res = cache2.get("disk_k")
    assert res is not None
    assert res["confidence"] == 0.88


def test_cache_clear(tmp_path):
    """38. Test SHAPCache clear method."""
    c_dir = str(tmp_path / "shap_clear")
    cache = SHAPCache(disk_dir=c_dir)
    cache.put("k_clear", {"a": 1})
    cache.clear()

    assert cache.get("k_clear") is None
    assert len(os.listdir(c_dir)) == 0


def test_cache_statistics():
    """39. Test SHAPCache get_statistics."""
    cache = SHAPCache(disk_dir=None)
    cache.get("missing")
    cache.put("k1", {"val": 1})
    cache.get("k1")

    stats = cache.get_statistics()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_ratio"] == 0.5


# -----------------------------------------------------------------------------
# GROUP 8: SHAPReportGenerator Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_report_generator_all_reports(tmp_path):
    """40. Test SHAPReportGenerator generate_all_reports."""
    out_dir = str(tmp_path / "reports")
    res = ExplanationResult(
        confidence=0.92,
        feature_importance={"f0": 0.7, "f1": 0.3},
        top_features=[("f0", 0.7), ("f1", 0.3)],
    )

    reports = SHAPReportGenerator.generate_all_reports(res, output_dir=out_dir)

    assert os.path.exists(reports["shap_report_json"])
    assert os.path.exists(reports["shap_importance_csv"])
    assert os.path.exists(reports["shap_report_md"])
    assert os.path.exists(reports["shap_report_html"])
    assert os.path.exists(reports["shap_table_tex"])


def test_report_generator_latex_table(tmp_path):
    """41. Test SHAPReportGenerator export_latex format."""
    tex_path = str(tmp_path / "table.tex")
    res = ExplanationResult(top_features=[("feature_a", 0.8), ("feature_b", 0.2)])

    SHAPReportGenerator.export_latex(res, tex_path)
    assert os.path.exists(tex_path)

    with open(tex_path, "r") as f:
        content = f.read()
    assert "\\begin{table}" in content
    assert "feature\\_a" in content


def test_report_generator_json_export(tmp_path):
    """42. Test SHAPReportGenerator export_json content."""
    json_path = str(tmp_path / "rep.json")
    res = ExplanationResult(confidence=0.95)
    cfg = SHAPConfig()

    SHAPReportGenerator.export_json(res, {}, cfg, json_path)
    with open(json_path, "r") as f:
        data = json.load(f)
    assert "explanation_result" in data
    assert "config" in data


def test_report_generator_markdown_export(tmp_path):
    """43. Test SHAPReportGenerator export_markdown content."""
    md_path = str(tmp_path / "rep.md")
    res = ExplanationResult(confidence=0.91, top_features=[("f0", 0.9)])
    cfg = SHAPConfig()

    SHAPReportGenerator.export_markdown(res, {}, cfg, md_path)
    with open(md_path, "r") as f:
        text = f.read()
    assert "# SHAP Explanation Report" in text
    assert "`f0`" in text


def test_report_generator_html_export(tmp_path):
    """44. Test SHAPReportGenerator export_html content."""
    html_path = str(tmp_path / "rep.html")
    res = ExplanationResult(confidence=0.89, top_features=[("f0", 0.9)])
    cfg = SHAPConfig()

    SHAPReportGenerator.export_html(res, {}, cfg, html_path)
    with open(html_path, "r") as f:
        html = f.read()
    assert "<html>" in html
    assert "<code>f0</code>" in html


# -----------------------------------------------------------------------------
# GROUP 9: SHAPVisualizer Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_visualizer_bar_plot(tmp_path):
    """45. Test SHAPVisualizer plot_bar."""
    save_path = str(tmp_path / "bar.png")
    shap_vals = np.random.randn(10, 5)

    res_path = SHAPVisualizer.plot_bar(shap_vals, save_path=save_path)
    assert os.path.exists(res_path)


def test_visualizer_summary_plot(tmp_path, synthetic_data):
    """46. Test SHAPVisualizer plot_summary."""
    bg_data, _, _ = synthetic_data
    save_path = str(tmp_path / "summary.png")
    shap_vals = np.random.randn(50, 10)

    res_path = SHAPVisualizer.plot_summary(shap_vals, bg_data, save_path=save_path)
    assert os.path.exists(res_path)


def test_visualizer_waterfall_plot(tmp_path):
    """47. Test SHAPVisualizer plot_waterfall."""
    save_path = str(tmp_path / "waterfall.png")
    s_single = np.random.randn(10)
    f_single = np.random.randn(10)

    res_path = SHAPVisualizer.plot_waterfall(0.5, s_single, f_single, save_path=save_path)
    assert os.path.exists(res_path)


def test_visualizer_force_plot(tmp_path):
    """48. Test SHAPVisualizer plot_force HTML export."""
    save_path = str(tmp_path / "force.html")
    s_single = np.random.randn(10)
    f_single = np.random.randn(10)

    res_path = SHAPVisualizer.plot_force(0.5, s_single, f_single, save_path=save_path)
    assert os.path.exists(res_path)


def test_visualizer_generate_all_plots(tmp_path, synthetic_data):
    """49. Test SHAPVisualizer generate_all_plots."""
    bg_data, _, _ = synthetic_data
    out_dir = str(tmp_path / "all_plots")
    shap_vals = np.random.randn(50, 10)

    plots = SHAPVisualizer.generate_all_plots(0.5, shap_vals, bg_data, output_dir=out_dir)
    assert os.path.exists(plots["shap_summary"])
    assert os.path.exists(plots["shap_bar"])
    assert os.path.exists(plots["shap_waterfall"])
    assert os.path.exists(plots["shap_force"])


# -----------------------------------------------------------------------------
# GROUP 10: ExplanationRegistry Integration Tests (3 Tests)
# -----------------------------------------------------------------------------

def test_registry_shap_lookup():
    """50. Test ExplanationRegistry lookup for SHAP explainer."""
    explainer_cls = ExplanationRegistry.lookup("shap")
    assert explainer_cls == SHAPExplainer


def test_registry_shap_aliases():
    """51. Test ExplanationRegistry lookup via SHAP aliases."""
    for alias in ["shapley", "kernel_shap", "tree_shap"]:
        target = ExplanationRegistry.lookup(alias)
        assert target == SHAPExplainer


def test_explanation_engine_integration(dummy_model, synthetic_data):
    """52. Test ExplanationEngine dispatching to registered SHAP explainer."""
    bg_data, instance, _ = synthetic_data
    engine = ExplanationEngine()
    result = engine.explain_prediction(dummy_model, instance, background_data=bg_data, method="shap")

    assert isinstance(result, ExplanationResult)
    assert "shap" in result.explanation_method


# -----------------------------------------------------------------------------
# GROUP 11: Framework Integrations Tests (4 Tests)
# -----------------------------------------------------------------------------

def test_experiment_manager_shap_logging(dummy_model, synthetic_data, tmp_path):
    """53. Test AegisExperimentManager logging SHAP ExplanationResult."""
    bg_data, instance, _ = synthetic_data
    explainer = SHAPExplainer(model=dummy_model, background_data=bg_data)
    res = explainer.explain_prediction(instance)

    exp_mgr = AegisExperimentManager(base_dir=str(tmp_path / "exp_shap"))
    exp_mgr.create_experiment("SHAP_Experiment")
    exp_mgr.log_explanation_result(res)

    assert os.path.exists(exp_mgr.exp_dir)


def test_shap_utils_helpers():
    """54. Test SHAPUtils helper methods: chunk_batch, rank_shap_features, aggregate."""
    matrix = np.random.randn(100, 10)
    chunks = SHAPUtils.chunk_batch(matrix, batch_size=30)
    assert len(chunks) == 4

    agg = SHAPUtils.aggregate_shap_values(matrix)
    assert len(agg) == 10

    ranked = SHAPUtils.rank_shap_features(matrix, top_k=5)
    assert len(ranked) == 5


def test_shap_utils_validation_helpers():
    """55. Test SHAPUtils validate_shap_inputs."""
    valid, errors = SHAPUtils.validate_shap_inputs(None, None)
    assert valid is False
    assert len(errors) == 2


def test_visualization_metadata_integration(dummy_model, synthetic_data, tmp_path):
    """56. Test SHAPVisualizer with custom VisualizationMetadata."""
    bg_data, _, _ = synthetic_data
    save_path = str(tmp_path / "custom_bar.png")
    meta = VisualizationMetadata.ieee_preset("IEEE SHAP Feature Importance")

    res_path = SHAPVisualizer.plot_bar(bg_data, save_path=save_path, viz_meta=meta)
    assert os.path.exists(res_path)


# -----------------------------------------------------------------------------
# GROUP 12: End-to-End Workflow & Error Handling Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_full_shap_end_to_end_lifecycle(synthetic_data, tmp_path):
    """
    57. Complete Integration Test:
        Background Dataset Selection
            ↓
        AegisQuantumAI Model Wrapper
            ↓
        SHAP Engine Execution
            ↓
        SHAP Statistics Calculation
            ↓
        Publication Plots Generation
            ↓
        Multi-Format Report Export (JSON, CSV, MD, HTML, TeX).
    """
    bg_data, instance, labels = synthetic_data
    out_dir = str(tmp_path / "full_shap_e2e")

    model = AegisQuantumAI(input_dim=10, num_classes=2)
    cfg = SHAPConfig(
        output_dir=out_dir,
        background_size=20,
        nsamples=50,
        export_formats=["json", "csv", "markdown", "html"],
    )

    explainer = SHAPExplainer(model=model, background_data=bg_data, config=cfg)
    result = explainer.explain_prediction(instance, output_dir=out_dir)

    assert os.path.exists(os.path.join(out_dir, "shap_summary.png"))
    assert os.path.exists(os.path.join(out_dir, "shap_bar.png"))
    assert os.path.exists(os.path.join(out_dir, "shap_waterfall.png"))
    assert os.path.exists(os.path.join(out_dir, "shap_force.html"))
    assert os.path.exists(os.path.join(out_dir, "shap_report.json"))
    assert os.path.exists(os.path.join(out_dir, "shap_importance.csv"))
    assert os.path.exists(os.path.join(out_dir, "shap_report.md"))
    assert os.path.exists(os.path.join(out_dir, "shap_report.html"))
    assert os.path.exists(os.path.join(out_dir, "shap_table.tex"))


def test_shap_unloaded_model_error():
    """58. Test SHAPExplainer raises error when model is None."""
    explainer = SHAPExplainer()
    with pytest.raises(ValueError):
        explainer.explain_prediction(np.zeros((1, 10)))


def test_shap_different_feature_dimensions(tmp_path):
    """59-60. Test SHAP pipeline across different feature dimension sizes (e.g. 15, 30)."""
    for dim in (15, 30):
        out_dir = str(tmp_path / f"dim_{dim}")
        model = DummyNeuralNet(in_features=dim, num_classes=2)
        sample = np.random.randn(1, dim).astype(np.float32)
        bg = np.random.randn(20, dim).astype(np.float32)

        explainer = SHAPExplainer(model=model, background_data=bg)
        res = explainer.explain_prediction(sample, output_dir=out_dir)
        assert len(res.feature_importance) == dim


def test_shap_legacy_explainer_backward_compatibility(dummy_model, synthetic_data, tmp_path):
    """61. Test legacy AegisSHAPExplainer backwards compatibility."""
    bg_data, instance, _ = synthetic_data
    out_dir = str(tmp_path / "legacy_shap")

    from app.explainability.shap_explainer import AegisSHAPExplainer
    explainer = AegisSHAPExplainer(model=dummy_model, background_data=bg_data)
    shap_vals = explainer.explain_instance(instance, nsamples=20)

    assert isinstance(shap_vals, np.ndarray)
    paths = explainer.save_plots(shap_vals, instance, output_dir=out_dir)
    assert os.path.exists(paths["shap_bar_path"])
