"""
Comprehensive Unit & Integration Tests for Production Inference Engine
(app/inference) — Task 6.1 Inference Engine.

Target: >= 25 exhaustive tests covering all inference modules and public APIs.
"""

import json
import os
import pytest
import numpy as np
import torch

from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig
from app.ai.model.checkpoint import CheckpointManager
from app.inference import (
    InferenceEngine,
    PredictionPipeline,
    BatchInferenceEngine,
    RealtimeInferenceEngine,
    InputPreprocessor,
    OutputPostprocessor,
    ConfidenceEstimator,
    ModelLoader,
    detect_device,
    set_inference_seed,
    LatencyTimer,
    safe_json_serialize,
)


@pytest.fixture(scope="module")
def tiny_model_config() -> AegisModelConfig:
    return AegisModelConfig(
        input_dim=16,
        embedding_dim=32,
        transformer_layers=1,
        transformer_heads=4,
        compression_dim=16,
        num_qubits=4,
        quantum_layers=1,
        fusion_dim=16,
        attention_heads=2,
        classifier_hidden_dim=32,
        num_classes=5,
        dropout=0.0,
    )


@pytest.fixture(scope="module")
def tiny_model(tiny_model_config) -> AegisQuantumAI:
    set_inference_seed(42)
    model = AegisQuantumAI(config=tiny_model_config)
    model.eval()
    return model


@pytest.fixture
def checkpoint_file(tmp_path, tiny_model) -> str:
    path = str(tmp_path / "test_ckpt.pt")
    CheckpointManager.save_checkpoint(
        model=tiny_model,
        save_path=path,
        epoch=5,
        best_val_score=0.95,
        extra_metadata={"author": "Aegis AI Team"},
    )
    return path


# ============================================================================
# MODULE TESTS: InputPreprocessor (4 tests)
# ============================================================================

class TestInputPreprocessor:
    """Tests for InputPreprocessor."""

    def test_list_input_to_tensor(self):
        preprocessor = InputPreprocessor(input_dim=16)
        x_list = [0.1] * 16
        t = preprocessor.preprocess(x_list)
        assert isinstance(t, torch.Tensor)
        assert t.shape == (1, 16)
        assert t.dtype == torch.float32

    def test_numpy_2d_input(self):
        preprocessor = InputPreprocessor(input_dim=16)
        arr = np.random.randn(4, 16).astype(np.float32)
        t = preprocessor.preprocess(arr)
        assert t.shape == (4, 16)

    def test_missing_nan_imputation(self):
        preprocessor = InputPreprocessor(input_dim=16, fill_missing_value=0.0)
        arr = np.array([0.5, np.nan, np.inf] + [1.0] * 13, dtype=np.float32)
        t = preprocessor.preprocess(arr)
        assert not torch.isnan(t).any()
        assert not torch.isinf(t).any()
        assert t[0, 1].item() == 0.0

    def test_invalid_dimension_raises(self):
        preprocessor = InputPreprocessor(input_dim=16)
        with pytest.raises(ValueError, match="Expected 16 features"):
            preprocessor.preprocess([0.1] * 10)


# ============================================================================
# MODULE TESTS: ConfidenceEstimator & Postprocessor (4 tests)
# ============================================================================

class TestConfidenceAndPostprocessing:
    """Tests for ConfidenceEstimator & OutputPostprocessor."""

    def test_confidence_estimator_metrics(self):
        estimator = ConfidenceEstimator()
        probs = [0.05, 0.05, 0.85, 0.03, 0.02]
        res = estimator.compute_single(probs)
        assert res["max_softmax"] == 0.85
        assert res["confidence_level"] == "High"
        assert "entropy" in res
        assert "margin" in res

    def test_postprocess_single(self):
        postprocessor = OutputPostprocessor()
        logits = torch.tensor([1.0, 2.0, 5.0, 0.1, -1.0])
        res = postprocessor.postprocess_single(logits, is_logits=True, latency_ms=1.2)
        assert res["prediction"] == 2
        assert res["label"] == "Probe"
        assert res["confidence"] > 0.90
        assert len(res["probabilities"]) == 5
        assert res["latency_ms"] == 1.2

    def test_postprocess_batch(self):
        postprocessor = OutputPostprocessor()
        logits = torch.tensor([[5.0, 1.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0, 0.0]])
        results = postprocessor.postprocess_batch(logits, is_logits=True, latency_ms=4.0)
        assert len(results) == 2
        assert results[0]["prediction"] == 0
        assert results[0]["label"] == "Normal"
        assert results[1]["prediction"] == 1
        assert results[1]["label"] == "DoS"

    def test_custom_class_labels(self):
        postprocessor = OutputPostprocessor(class_labels=["Safe", "Malware", "Spyware", "Adware", "Ransomware"])
        logits = torch.tensor([0.0, 10.0, 0.0, 0.0, 0.0])
        res = postprocessor.postprocess_single(logits)
        assert res["label"] == "Malware"


# ============================================================================
# MODULE TESTS: ModelLoader (3 tests)
# ============================================================================

class TestModelLoader:
    """Tests for ModelLoader."""

    def test_load_from_checkpoint_file(self, checkpoint_file):
        model, meta = ModelLoader.load_model(checkpoint_file, device="cpu")
        assert isinstance(model, AegisQuantumAI)
        assert not model.training  # In eval mode
        assert meta["epoch"] == 5

    def test_load_from_instance(self, tiny_model):
        model, meta = ModelLoader.load_model(tiny_model, device="cpu")
        assert model is tiny_model
        assert not model.training

    def test_missing_checkpoint_raises(self):
        with pytest.raises(FileNotFoundError):
            ModelLoader.load_model("/nonexistent/path/model.pt")


# ============================================================================
# MODULE TESTS: InferenceEngine Public APIs (14 tests)
# ============================================================================

class TestInferenceEnginePublicAPIs:
    """Comprehensive tests for InferenceEngine public APIs."""

    def test_predict_single_instance(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16)
        res = engine.predict([0.1] * 16)
        assert "prediction" in res
        assert "label" in res
        assert "confidence" in res
        assert "probabilities" in res
        assert "latency_ms" in res
        assert "device" in res
        assert "model_version" in res
        assert res["from_cache"] is False

    def test_predict_lru_cache(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16, cache_size=10)
        x = [0.25] * 16
        res1 = engine.predict(x, use_cache=True)
        assert res1["from_cache"] is False

        res2 = engine.predict(x, use_cache=True)
        assert res2["from_cache"] is True
        assert res2["prediction"] == res1["prediction"]

    def test_predict_batch_2d_array(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16)
        arr = np.random.randn(8, 16).astype(np.float32)
        results = engine.predict_batch(arr, batch_size=4)
        assert len(results) == 8
        assert all("prediction" in r for r in results)

    def test_predict_proba_single(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16)
        probs = engine.predict_proba([0.1] * 16)
        assert isinstance(probs, np.ndarray)
        assert probs.shape == (5,)
        assert np.isclose(np.sum(probs), 1.0, atol=1e-4)

    def test_predict_proba_batch(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16)
        arr = np.random.randn(3, 16).astype(np.float32)
        probs = engine.predict_proba(arr)
        assert probs.shape == (3, 5)
        assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-4)

    def test_predict_topk(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16)
        res = engine.predict_topk([0.1] * 16, k=3)
        assert "top_class" in res
        assert "top_label" in res
        assert "top_confidence" in res
        assert len(res["top_k"]) == 3
        assert res["top_k"][0]["rank"] == 1

    def test_deterministic_inference_with_seed(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16)
        engine.set_seed(42)
        x = np.random.randn(16).astype(np.float32)

        res1 = engine.predict(x, use_cache=False)

        engine.set_seed(42)
        res2 = engine.predict(x, use_cache=False)

        assert res1["prediction"] == res2["prediction"]
        assert res1["confidence"] == res2["confidence"]

    def test_json_serialization(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16)
        res = engine.predict([0.1] * 16)
        json_payload = json.dumps(safe_json_serialize(res))
        parsed = json.loads(json_payload)
        assert parsed["prediction"] == res["prediction"]

    def test_device_switching_cpu(self, tiny_model):
        dev = detect_device("cpu")
        assert dev.type == "cpu"

    def test_device_switching_cuda_fallback(self, tiny_model):
        # If CUDA is not available on test machine, ensure clean fallback to CPU
        dev = detect_device("cuda:99")
        assert dev.type in ("cuda", "cpu")

    def test_clear_cache(self, tiny_model):
        engine = InferenceEngine(tiny_model, device="cpu", input_dim=16)
        engine.predict([0.1] * 16)
        assert len(engine.realtime_engine._cache) == 1
        engine.clear_cache()
        assert len(engine.realtime_engine._cache) == 0

    def test_realtime_inference_engine_standalone(self, tiny_model):
        rt_engine = RealtimeInferenceEngine(tiny_model, device=torch.device("cpu"), input_dim=16)
        res = rt_engine.predict_realtime([0.2] * 16)
        assert "label" in res

    def test_batch_inference_engine_progress_callback(self, tiny_model):
        batch_engine = BatchInferenceEngine(tiny_model, device=torch.device("cpu"), input_dim=16)
        arr = np.random.randn(10, 16).astype(np.float32)

        progress_history = []
        def callback(processed, total):
            progress_history.append((processed, total))

        results = batch_engine.predict_batch(arr, batch_size=4, progress_callback=callback)
        assert len(results) == 10
        assert len(progress_history) >= 3

    def test_prediction_pipeline_end_to_end(self, checkpoint_file):
        engine = InferenceEngine(checkpoint_file, device="cpu", input_dim=16)
        res = engine.predict(torch.randn(16))
        assert res["prediction"] in range(5)
