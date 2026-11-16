"""
Comprehensive PyTorch Unit & Integration Tests for Task 7.1 — Explainable AI (XAI) Framework Foundation.

Tests XAIConfig, ExplanationResult, FeatureMetadata, ExplanationRegistry, ExplanationEngine,
ExplanationCache, ExplanationValidator, ExplanationSerializer, ExplanationStatistics,
ExplanationComparator, VisualizationMetadata, ExplanationLogger, ExplanationPipeline, and xai_utils.
"""

import asyncio
import os
import json
import tempfile
import time
import pytest
import numpy as np
import torch
import torch.nn as nn

from app.explainability import (
    XAIConfig,
    ExplanationResult,
    FeatureMetadata,
    ExplanationRegistry,
    register_explainer,
    ExplanationEngine,
    ExplanationCache,
    ExplanationValidator,
    ValidationReport,
    ExplanationSerializer,
    ExplanationStatistics,
    ExplanationComparator,
    VisualizationMetadata,
    ExplanationLogger,
    ExplanationPipeline,
    AegisExplainer,
    AegisExplainabilityEngine,
    to_numpy,
    to_tensor,
    normalize_importance_scores,
    rank_importance_scores,
    validate_feature_names,
    ensure_dir,
    normalize_feature_importance,
    rank_features,
    extract_top_k_features,
    threshold_importance,
    timer,
    set_seed,
    get_device,
    to_device,
)
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.experiment.experiment_manager import AegisExperimentManager


# Dummy Model for Testing
class DummyClassifier(nn.Module):
    def __init__(self, in_features=10, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.fc(x)


@pytest.fixture
def dummy_model():
    set_seed(42)
    return DummyClassifier(in_features=10, num_classes=2)


@pytest.fixture
def synthetic_sample():
    set_seed(42)
    sample_np = np.random.randn(1, 10).astype(np.float32)
    sample_tensor = torch.tensor(sample_np)
    return sample_np, sample_tensor


# -----------------------------------------------------------------------------
# GROUP 1: XAIConfig Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_config_defaults():
    """1. Test default parameters of XAIConfig."""
    cfg = XAIConfig()
    assert cfg.method == "default"
    assert cfg.cache_enabled is True
    assert cfg.top_k_features == 10
    assert cfg.validation_mode == "strict"
    assert cfg.validate() is True


def test_config_validation_invalid_top_k():
    """2. Test XAIConfig validation raises error for invalid top_k_features."""
    cfg = XAIConfig(top_k_features=0)
    with pytest.raises(ValueError):
        cfg.validate()


def test_config_validation_invalid_mode():
    """3. Test XAIConfig validation raises error for invalid validation_mode."""
    cfg = XAIConfig(validation_mode="invalid_mode")
    with pytest.raises(ValueError):
        cfg.validate()


def test_config_dict_serialization():
    """4. Test XAIConfig to_dict and from_dict roundtrip."""
    cfg = XAIConfig(method="shap", top_k_features=5, device="cpu")
    d = cfg.to_dict()
    assert d["method"] == "shap"
    cfg2 = XAIConfig.from_dict(d)
    assert cfg2.top_k_features == 5


def test_config_json_serialization():
    """5. Test XAIConfig to_json and from_json roundtrip."""
    cfg = XAIConfig(method="lime", random_seed=123)
    json_str = cfg.to_json()
    cfg2 = XAIConfig.from_json(json_str)
    assert cfg2.method == "lime"
    assert cfg2.random_seed == 123


# -----------------------------------------------------------------------------
# GROUP 2: ExplanationResult Tests (7 Tests)
# -----------------------------------------------------------------------------

def test_explanation_result_defaults():
    """6. Test ExplanationResult default values and initialization."""
    res = ExplanationResult()
    assert res.confidence == 0.0
    assert res.explanation_method == "default"
    assert isinstance(res.feature_importance, dict)


def test_explanation_result_to_dict():
    """7. Test ExplanationResult serialization to dictionary."""
    res = ExplanationResult(
        prediction=1,
        confidence=0.95,
        feature_importance={"f0": 0.8, "f1": 0.2},
        top_features=[("f0", 0.8), ("f1", 0.2)],
    )
    d = res.to_dict()
    assert d["confidence"] == 0.95
    assert d["feature_importance"]["f0"] == 0.8


def test_explanation_result_json_roundtrip():
    """8. Test ExplanationResult JSON serialization roundtrip."""
    res = ExplanationResult(
        prediction=0,
        confidence=0.88,
        explanation_method="saliency",
        top_features=[("f0", 0.5)],
    )
    json_str = res.to_json()
    res2 = ExplanationResult.from_json(json_str)
    assert res2.explanation_method == "saliency"
    assert res2.confidence == 0.88


def test_explanation_result_csv_export_import(tmp_path):
    """9. Test ExplanationResult CSV export and re-import."""
    res = ExplanationResult(
        feature_importance={"feat_a": 0.6, "feat_b": 0.4},
        top_features=[("feat_a", 0.6), ("feat_b", 0.4)],
    )
    csv_path = str(tmp_path / "result.csv")
    res.to_csv(csv_path)

    res2 = ExplanationResult.from_csv(csv_path)
    assert "feat_a" in res2.feature_importance
    assert res2.feature_importance["feat_a"] == 0.6


def test_explanation_result_pretty_print():
    """10. Test ExplanationResult pretty_print formatting."""
    res = ExplanationResult(
        explanation_method="integrated_gradients",
        confidence=0.92,
        top_features=[("f0", 0.7), ("f1", 0.3)],
    )
    summary = res.pretty_print()
    assert "INTEGRATED_GRADIENTS" in summary
    assert "0.9200" in summary
    assert "f0" in summary


def test_explanation_result_equality():
    """11. Test ExplanationResult equality operator."""
    res1 = ExplanationResult(explanation_method="shap", confidence=0.9, experiment_id="exp1")
    res2 = ExplanationResult(explanation_method="shap", confidence=0.9, experiment_id="exp1")
    res3 = ExplanationResult(explanation_method="lime", confidence=0.5, experiment_id="exp1")

    assert res1 == res2
    assert res1 != res3


def test_explanation_result_hashing():
    """12. Test ExplanationResult hash capability."""
    res = ExplanationResult(explanation_method="shap", confidence=0.95, experiment_id="exp1")
    h = hash(res)
    assert isinstance(h, int)


# -----------------------------------------------------------------------------
# GROUP 3: FeatureMetadata Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_feature_metadata_lookup():
    """13. Test FeatureMetadata lookup_feature method."""
    meta = FeatureMetadata(
        feature_names=["f0", "f1"],
        descriptions={"f0": "Network Packet Size"},
        categories={"f0": "network", "f1": "system"},
        units={"f0": "bytes"},
    )
    info = meta.lookup_feature("f0")
    assert info["name"] == "f0"
    assert info["description"] == "Network Packet Size"
    assert info["unit"] == "bytes"
    assert info["category"] == "network"


def test_feature_metadata_missing_key_error():
    """14. Test FeatureMetadata raises KeyError for non-existent feature."""
    meta = FeatureMetadata(feature_names=["f0"])
    with pytest.raises(KeyError):
        meta.lookup_feature("unknown_feat")


def test_feature_metadata_filtering():
    """15. Test FeatureMetadata filter_features by category."""
    meta = FeatureMetadata(
        feature_names=["f0", "f1", "f2"],
        categories={"f0": "net", "f1": "net", "f2": "host"},
    )
    filtered = meta.filter_features(category="net")
    assert filtered == ["f0", "f1"]


def test_feature_metadata_grouping():
    """16. Test FeatureMetadata group_features_by method."""
    meta = FeatureMetadata(
        feature_names=["f0", "f1", "f2"],
        categories={"f0": "net", "f1": "net", "f2": "host"},
    )
    grouped = meta.group_features_by("category")
    assert grouped["net"] == ["f0", "f1"]
    assert grouped["host"] == ["f2"]


def test_feature_metadata_dict_roundtrip():
    """17. Test FeatureMetadata to_dict and from_dict roundtrip."""
    meta = FeatureMetadata(feature_names=["f0"], domain_info={"source": "KDD"})
    d = meta.to_dict()
    meta2 = FeatureMetadata.from_dict(d)
    assert meta2.feature_names == ["f0"]
    assert meta2.domain_info["source"] == "KDD"


# -----------------------------------------------------------------------------
# GROUP 4: ExplanationRegistry Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_registry_register_and_lookup():
    """18. Test registering and looking up an explainer algorithm."""

    class MockExplainer:
        pass

    ExplanationRegistry.register("mock_algo", MockExplainer, priority=10)
    target = ExplanationRegistry.lookup("mock_algo")
    assert target == MockExplainer


def test_registry_decorator():
    """19. Test @register_explainer decorator."""

    @register_explainer("decorated_explainer", priority=5)
    class DecoratedExplainer:
        pass

    assert ExplanationRegistry.lookup("decorated_explainer") == DecoratedExplainer


def test_registry_duplicate_prevention():
    """20. Test registry raises error on duplicate registration without overwrite."""

    class DummyExplainer:
        pass

    ExplanationRegistry.register("unique_name", DummyExplainer)
    with pytest.raises(ValueError):
        ExplanationRegistry.register("unique_name", DummyExplainer, overwrite=False)


def test_registry_list_and_priority():
    """21. Test listing explainers sorted by priority."""

    class HighPriority:
        pass

    class LowPriority:
        pass

    ExplanationRegistry.register("high_p", HighPriority, priority=999)
    ExplanationRegistry.register("low_p", LowPriority, priority=10)

    listed = ExplanationRegistry.list_explainers()
    assert listed[0]["name"] == "high_p"


def test_registry_unregister():
    """22. Test unregistering an explainer."""

    class TempExplainer:
        pass

    ExplanationRegistry.register("temp_exp", TempExplainer)
    assert ExplanationRegistry.unregister("temp_exp") is True
    with pytest.raises(KeyError):
        ExplanationRegistry.lookup("temp_exp")


def test_registry_default_explainer():
    """23. Test setting and getting default explainer."""

    class DefaultExp:
        pass

    ExplanationRegistry.register("def_exp", DefaultExp, default=True)
    assert ExplanationRegistry.get_default() == DefaultExp


# -----------------------------------------------------------------------------
# GROUP 5: ExplanationEngine Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_engine_explain_prediction(dummy_model, synthetic_sample):
    """24. Test ExplanationEngine explain_prediction for single instance."""
    sample_np, _ = synthetic_sample
    engine = ExplanationEngine()
    result = engine.explain_prediction(dummy_model, sample_np, method="default")

    assert isinstance(result, ExplanationResult)
    assert result.confidence >= 0.0
    assert len(result.feature_importance) == 10


def test_engine_async_explain_prediction(dummy_model, synthetic_sample):
    """25. Test ExplanationEngine async_explain_prediction coroutine."""
    sample_np, _ = synthetic_sample
    engine = ExplanationEngine()

    async def run_async():
        return await engine.async_explain_prediction(dummy_model, sample_np)

    result = asyncio.run(run_async())
    assert isinstance(result, ExplanationResult)
    assert len(result.feature_importance) == 10


def test_engine_explain_batch(dummy_model):
    """26. Test ExplanationEngine explain_batch on tensor array."""
    batch_data = np.random.randn(5, 10).astype(np.float32)
    engine = ExplanationEngine()
    results = engine.explain_batch(dummy_model, batch_data)

    assert len(results) == 5
    assert all(isinstance(r, ExplanationResult) for r in results)


def test_engine_explain_model(dummy_model):
    """27. Test ExplanationEngine explain_model global aggregation."""
    batch_data = np.random.randn(8, 10).astype(np.float32)
    engine = ExplanationEngine()
    global_res = engine.explain_model(dummy_model, batch_data)

    assert global_res.prediction == "global_aggregated"
    assert len(global_res.feature_importance) == 10


def test_engine_cache_hit_tracking(dummy_model, synthetic_sample):
    """28. Test ExplanationEngine cache hits and misses tracking."""
    sample_np, _ = synthetic_sample
    cfg = XAIConfig(cache_enabled=True)
    cache = ExplanationCache(disk_dir=None)
    engine = ExplanationEngine(config=cfg, cache=cache)

    res1 = engine.explain_prediction(dummy_model, sample_np)
    assert engine.cache_misses == 1

    res2 = engine.explain_prediction(dummy_model, sample_np)
    assert engine.cache_hits == 1
    assert res1.confidence == res2.confidence


def test_engine_explain_experiment(dummy_model, synthetic_sample):
    """29. Test ExplanationEngine explain_experiment attaches experiment ID."""
    sample_np, _ = synthetic_sample
    engine = ExplanationEngine()
    res = engine.explain_experiment("EXP_999", dummy_model, sample_np)
    assert res.experiment_id == "EXP_999"


# -----------------------------------------------------------------------------
# GROUP 6: ExplanationCache Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_cache_put_and_get():
    """30. Test ExplanationCache put and get operations."""
    cache = ExplanationCache(disk_dir=None)
    res = ExplanationResult(confidence=0.99)
    cache.put("key1", res)

    retrieved = cache.get("key1")
    assert retrieved is not None
    assert retrieved.confidence == 0.99


def test_cache_lru_eviction():
    """31. Test ExplanationCache LRU eviction when max_size is exceeded."""
    cache = ExplanationCache(max_size=2, disk_dir=None)
    cache.put("k1", ExplanationResult(confidence=0.1))
    cache.put("k2", ExplanationResult(confidence=0.2))
    cache.put("k3", ExplanationResult(confidence=0.3))  # Evicts k1

    assert cache.get("k1") is None
    assert cache.get("k2") is not None
    assert cache.get("k3") is not None


def test_cache_ttl_expiration():
    """32. Test ExplanationCache TTL expiration."""
    cache = ExplanationCache(ttl_seconds=0.1, disk_dir=None)
    cache.put("k1", ExplanationResult(confidence=0.5))
    time.sleep(0.15)
    assert cache.get("k1") is None


def test_cache_disk_persistence(tmp_path):
    """33. Test ExplanationCache save to and load from disk."""
    cache_dir = str(tmp_path / "cache_test")
    cache = ExplanationCache(disk_dir=cache_dir, use_compression=False)

    res = ExplanationResult(confidence=0.77, explanation_method="test_disk")
    cache.put("key_disk", res)

    cache2 = ExplanationCache(disk_dir=cache_dir, use_compression=False)
    loaded_count = cache2.load_from_disk()
    assert loaded_count >= 1
    retrieved = cache2.get("key_disk")
    assert retrieved is not None
    assert retrieved.explanation_method == "test_disk"


def test_cache_compression(tmp_path):
    """34. Test ExplanationCache disk file compression."""
    cache_dir = str(tmp_path / "cache_gz")
    cache = ExplanationCache(disk_dir=cache_dir, use_compression=True)

    res = ExplanationResult(confidence=0.88)
    cache.put("gz_key", res)

    assert os.path.exists(os.path.join(cache_dir, "gz_key.json.gz"))


def test_cache_statistics():
    """35. Test ExplanationCache get_statistics."""
    cache = ExplanationCache(disk_dir=None)
    cache.get("missing")
    cache.put("k1", ExplanationResult())
    cache.get("k1")

    stats = cache.get_statistics()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_ratio"] == 0.5


# -----------------------------------------------------------------------------
# GROUP 7: ExplanationValidator Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_validator_valid_result():
    """36. Test ExplanationValidator returns valid report for correct result."""
    res = ExplanationResult(
        prediction=1,
        confidence=0.9,
        prediction_probability=[0.1, 0.9],
        feature_importance={"f0": 0.5, "f1": 0.5},
    )
    report = ExplanationValidator.validate(res)
    assert report.is_valid is True
    assert len(report.errors) == 0


def test_validator_invalid_confidence():
    """37. Test ExplanationValidator catches confidence out of range."""
    res = ExplanationResult(confidence=1.5, feature_importance={"f0": 0.5})
    report = ExplanationValidator.validate(res)
    assert report.is_valid is False
    assert any("Confidence" in e for e in report.errors)


def test_validator_nan_in_importance():
    """38. Test ExplanationValidator detects NaN in feature importance."""
    res = ExplanationResult(confidence=0.5, feature_importance={"f0": np.nan, "f1": 0.5})
    report = ExplanationValidator.validate(res)
    assert report.is_valid is False
    assert any("NaN" in e for e in report.errors)


def test_validator_dimension_mismatch():
    """39. Test ExplanationValidator detects dimension mismatch against expected_num_features."""
    res = ExplanationResult(confidence=0.5, feature_importance={"f0": 0.5})
    report = ExplanationValidator.validate(res, expected_num_features=10)
    assert report.is_valid is False
    assert any("mismatch" in e for e in report.errors)


def test_validator_probability_sum_warning():
    """40. Test ExplanationValidator issues warning for unnormalized probability distribution."""
    res = ExplanationResult(
        prediction=0,
        confidence=0.8,
        prediction_probability=[0.8, 0.8],  # Sum = 1.6
        feature_importance={"f0": 0.5},
    )
    report = ExplanationValidator.validate(res)
    assert any("sum" in w for w in report.warnings)


# -----------------------------------------------------------------------------
# GROUP 8: ExplanationSerializer Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_serializer_export_json_and_import(tmp_path):
    """41. Test ExplanationSerializer export_json and import_json."""
    res = ExplanationResult(confidence=0.94, explanation_method="serializer_test")
    file_path = str(tmp_path / "exp.json")

    ExplanationSerializer.export_json(res, file_path, pretty=True)
    assert os.path.exists(file_path)

    res2 = ExplanationSerializer.import_json(file_path)
    assert res2.explanation_method == "serializer_test"


def test_serializer_compressed_json(tmp_path):
    """42. Test ExplanationSerializer export_compressed_json and import."""
    res = ExplanationResult(confidence=0.91)
    file_path = str(tmp_path / "exp.json.gz")

    ExplanationSerializer.export_compressed_json(res, file_path)
    assert os.path.exists(file_path)

    res2 = ExplanationSerializer.import_compressed_json(file_path)
    assert res2.confidence == 0.91


def test_serializer_export_yaml(tmp_path):
    """43. Test ExplanationSerializer export_yaml and import_yaml."""
    res = ExplanationResult(confidence=0.85, explanation_method="yaml_test")
    file_path = str(tmp_path / "exp.yaml")

    ExplanationSerializer.export_yaml(res, file_path)
    assert os.path.exists(file_path)

    res2 = ExplanationSerializer.import_yaml(file_path)
    assert res2.explanation_method == "yaml_test"


def test_serializer_export_markdown(tmp_path):
    """44. Test ExplanationSerializer export_markdown format."""
    res = ExplanationResult(
        explanation_method="shap",
        confidence=0.96,
        top_features=[("feature_0", 0.7), ("feature_1", 0.3)],
    )
    md_path = str(tmp_path / "exp.md")
    md_str = ExplanationSerializer.export_markdown(res, md_path)

    assert "# XAI Explanation Report" in md_str
    assert "| `feature_0` |" in md_str
    assert os.path.exists(md_path)


def test_serializer_export_html(tmp_path):
    """45. Test ExplanationSerializer export_html format."""
    res = ExplanationResult(
        explanation_method="lime",
        confidence=0.89,
        top_features=[("feat_a", 0.8)],
    )
    html_path = str(tmp_path / "exp.html")
    html_str = ExplanationSerializer.export_html(res, html_path)

    assert "<html>" in html_str
    assert "feat_a" in html_str
    assert os.path.exists(html_path)


def test_serializer_export_batch_json(tmp_path):
    """46. Test ExplanationSerializer export_batch_json for multiple results."""
    results = [ExplanationResult(confidence=0.1), ExplanationResult(confidence=0.2)]
    batch_path = str(tmp_path / "batch.json")

    ExplanationSerializer.export_batch_json(results, batch_path)
    assert os.path.exists(batch_path)

    with open(batch_path, "r") as f:
        data = json.load(f)
    assert len(data) == 2


# -----------------------------------------------------------------------------
# GROUP 9: ExplanationStatistics Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_statistics_compute_summary():
    """47. Test ExplanationStatistics compute_summary calculation."""
    imp = {"f0": 0.5, "f1": 0.3, "f2": 0.2}
    stats = ExplanationStatistics.compute_summary(imp)

    assert stats["count"] == 3
    assert stats["mean"] == pytest.approx(0.3333, abs=1e-3)
    assert "entropy" in stats
    assert "sparsity" in stats
    assert "top_k_coverage" in stats


def test_statistics_compute_batch_summary():
    """48. Test ExplanationStatistics compute_batch_summary over list."""
    results = [
        ExplanationResult(execution_time=0.1, confidence=0.9, feature_importance={"f0": 0.8}),
        ExplanationResult(execution_time=0.2, confidence=0.8, feature_importance={"f0": 0.7}),
    ]
    summary = ExplanationStatistics.compute_batch_summary(results)

    assert summary["total_explanations"] == 2
    assert summary["mean_execution_time"] == pytest.approx(0.15)
    assert summary["mean_confidence"] == pytest.approx(0.85)


def test_statistics_ranking_agreement():
    """49. Test ExplanationStatistics ranking_agreement metrics."""
    imp1 = {"f0": 0.9, "f1": 0.5, "f2": 0.1}
    imp2 = {"f0": 0.8, "f1": 0.6, "f2": 0.2}

    agree = ExplanationStatistics.ranking_agreement(imp1, imp2)
    assert agree["spearman_rho"] > 0.8
    assert agree["kendall_tau"] > 0.8


def test_statistics_sparsity_calculation():
    """50. Test ExplanationStatistics sparsity for sparse array."""
    imp = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    stats = ExplanationStatistics.compute_summary(imp)
    assert stats["sparsity"] == 0.8


def test_statistics_entropy_calculation():
    """51. Test ExplanationStatistics entropy for uniform vs skewed distributions."""
    uniform_imp = np.array([0.25, 0.25, 0.25, 0.25])
    skewed_imp = np.array([0.97, 0.01, 0.01, 0.01])

    stats_u = ExplanationStatistics.compute_summary(uniform_imp)
    stats_s = ExplanationStatistics.compute_summary(skewed_imp)

    assert stats_u["entropy"] > stats_s["entropy"]


# -----------------------------------------------------------------------------
# GROUP 10: ExplanationComparator Tests (5 Tests)
# -----------------------------------------------------------------------------

def test_comparator_compare_results():
    """52. Test ExplanationComparator compare_results between two explainers."""
    res_a = ExplanationResult(
        explanation_method="shap",
        feature_importance={"f0": 0.8, "f1": 0.2},
        top_features=[("f0", 0.8), ("f1", 0.2)],
    )
    res_b = ExplanationResult(
        explanation_method="lime",
        feature_importance={"f0": 0.75, "f1": 0.25},
        top_features=[("f0", 0.75), ("f1", 0.25)],
    )

    comp = ExplanationComparator.compare_results(res_a, res_b)
    assert comp["cosine_similarity"] > 0.95
    assert comp["top_k_overlap"] == 1.0
    assert comp["agreement_score"] > 0.9


def test_comparator_compare_multiple():
    """53. Test ExplanationComparator compare_multiple across 3 results."""
    r1 = ExplanationResult(explanation_method="shap", feature_importance={"f0": 0.9, "f1": 0.1})
    r2 = ExplanationResult(explanation_method="lime", feature_importance={"f0": 0.8, "f1": 0.2})
    r3 = ExplanationResult(explanation_method="attn", feature_importance={"f0": 0.85, "f1": 0.15})

    summary = ExplanationComparator.compare_multiple([r1, r2, r3])
    assert summary["num_explainers"] == 3
    assert len(summary["agreement_matrix"]) == 3


def test_comparator_report_generation():
    """54. Test ExplanationComparator generate_comparison_report output."""
    r1 = ExplanationResult(explanation_method="shap", feature_importance={"f0": 0.9})
    r2 = ExplanationResult(explanation_method="lime", feature_importance={"f0": 0.8})

    report_md = ExplanationComparator.generate_comparison_report([r1, r2])
    assert "# XAI Explainer Comparison Report" in report_md
    assert "`shap`" in report_md
    assert "`lime`" in report_md


def test_comparator_disagreeing_explainers():
    """55. Test ExplanationComparator on inverted feature importances."""
    r1 = ExplanationResult(explanation_method="shap", feature_importance={"f0": 1.0, "f1": 0.0}, top_features=[("f0", 1.0)])
    r2 = ExplanationResult(explanation_method="lime", feature_importance={"f0": 0.0, "f1": 1.0}, top_features=[("f1", 1.0)])

    comp = ExplanationComparator.compare_results(r1, r2, top_k=1)
    assert comp["cosine_similarity"] == 0.0
    assert comp["top_k_overlap"] == 0.0



def test_comparator_empty_results():
    """56. Test ExplanationComparator with empty list."""
    summary = ExplanationComparator.compare_multiple([])
    assert summary == {}


# -----------------------------------------------------------------------------
# GROUP 11: VisualizationMetadata & Logger Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_visualization_metadata_defaults():
    """57. Test VisualizationMetadata defaults and to_dict/from_dict."""
    viz = VisualizationMetadata(title="Custom Title", dpi=600)
    assert viz.dpi == 600
    d = viz.to_dict()
    assert d["title"] == "Custom Title"

    viz2 = VisualizationMetadata.from_dict(d)
    assert viz2.title == "Custom Title"


def test_visualization_metadata_ieee_preset():
    """58. Test VisualizationMetadata ieee_preset factory method."""
    viz = VisualizationMetadata.ieee_preset("IEEE Figure 1")
    assert viz.dpi == 300
    assert viz.export_format == "pdf"
    assert viz.font_family == "serif"


def test_logger_request_and_execution_logging():
    """59. Test ExplanationLogger request and execution logging."""
    logger_inst = ExplanationLogger(log_dir=None)
    req_id = logger_inst.log_request("shap", "AegisQuantumAI")
    logger_inst.log_execution(req_id, exec_time=0.25, success=True)

    history = logger_inst.get_history()
    assert len(history) == 2
    assert history[0]["method"] == "shap"
    assert history[1]["execution_time_seconds"] == 0.25


def test_logger_cache_hit_and_miss_logging():
    """60. Test ExplanationLogger cache hit and miss tracking."""
    logger_inst = ExplanationLogger(log_dir=None)
    logger_inst.log_cache_hit("req1", "key123")
    logger_inst.log_cache_miss("req1", "key456")

    history = logger_inst.get_history()
    assert history[0]["event"] == "cache_hit"
    assert history[1]["event"] == "cache_miss"


def test_logger_export_logs(tmp_path):
    """61. Test ExplanationLogger export_logs to JSON."""
    log_dir = str(tmp_path / "logs")
    logger_inst = ExplanationLogger(log_dir=log_dir)
    logger_inst.log_request("test_method", "model")

    exported_path = logger_inst.export_logs()
    assert os.path.exists(exported_path)


# -----------------------------------------------------------------------------
# GROUP 12: ExplanationPipeline & Utilities & Integration Tests (6 Tests)
# -----------------------------------------------------------------------------

def test_explanation_pipeline_end_to_end(dummy_model, synthetic_sample, tmp_path):
    """62. Test ExplanationPipeline full end-to-end execution and artifact export."""
    sample_np, _ = synthetic_sample
    out_dir = str(tmp_path / "pipeline_out")
    cfg = XAIConfig(output_dir=out_dir, export_formats=["json", "csv", "markdown", "html"])

    pipeline = ExplanationPipeline(config=cfg)
    result = pipeline.run(dummy_model, sample_np, method="default")

    assert isinstance(result, ExplanationResult)
    assert os.path.exists(os.path.join(out_dir, "explanation.json"))
    assert os.path.exists(os.path.join(out_dir, "explanation.csv"))
    assert os.path.exists(os.path.join(out_dir, "explanation.md"))
    assert os.path.exists(os.path.join(out_dir, "explanation.html"))


def test_xai_utils_functions(synthetic_sample):
    """63. Test xai_utils helpers: to_numpy, to_tensor, rank_features, timer, set_seed."""
    sample_np, sample_tensor = synthetic_sample

    arr = to_numpy(sample_tensor)
    assert isinstance(arr, np.ndarray)

    t = to_tensor(sample_np, device="cpu")
    assert isinstance(t, torch.Tensor)

    scores = np.array([0.1, 0.9, 0.4])
    ranked = rank_features(scores)
    assert ranked[0][0] == "feature_1"

    with timer("test_label") as t_info:
        time.sleep(0.01)
    assert t_info["elapsed"] > 0.0


def test_experiment_manager_xai_integration(dummy_model, synthetic_sample, tmp_path):
    """64. Test AegisExperimentManager log_explanation_result integration."""
    sample_np, _ = synthetic_sample
    engine = ExplanationEngine()
    res = engine.explain_prediction(dummy_model, sample_np)

    exp_mgr = AegisExperimentManager(base_dir=str(tmp_path / "exp"))
    exp_mgr.create_experiment("XAI_Integration_Test")
    exp_mgr.log_explanation_result(res)

    assert os.path.exists(exp_mgr.exp_dir)


def test_legacy_backward_compatibility(synthetic_sample, tmp_path):
    """65. Test AegisExplainer and AegisExplainabilityEngine legacy imports and usage."""
    sample_np, _ = synthetic_sample
    model = AegisQuantumAI(input_dim=10, num_classes=2)

    engine = AegisExplainabilityEngine(device="cpu")
    res = engine.explain_prediction(
        model,
        sample_np,
        background_data=np.random.randn(5, 10).astype(np.float32),
        output_dir=str(tmp_path / "legacy_xai"),
    )

    assert isinstance(res, ExplanationResult)
    assert "feature_importance" in res.to_dict()
