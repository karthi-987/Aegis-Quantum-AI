"""
Aegis Quantum AI — Production Inference Engine.

Public API surface for the inference package.
"""

from app.inference.inference_engine import InferenceEngine
from app.inference.prediction_pipeline import PredictionPipeline
from app.inference.batch_inference import BatchInferenceEngine
from app.inference.realtime_inference import RealtimeInferenceEngine
from app.inference.preprocessing import InputPreprocessor
from app.inference.postprocessing import OutputPostprocessor
from app.inference.confidence_estimator import ConfidenceEstimator
from app.inference.model_loader import ModelLoader
from app.inference.inference_utils import (
    detect_device,
    set_inference_seed,
    LatencyTimer,
    batch_splitter,
    safe_json_serialize,
)

__all__ = [
    "InferenceEngine",
    "PredictionPipeline",
    "BatchInferenceEngine",
    "RealtimeInferenceEngine",
    "InputPreprocessor",
    "OutputPostprocessor",
    "ConfidenceEstimator",
    "ModelLoader",
    "detect_device",
    "set_inference_seed",
    "LatencyTimer",
    "batch_splitter",
    "safe_json_serialize",
]
