"""
Pytest Unit Test Suite for Frontend Model Integration.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest
import torch

from app.dashboard.prediction_dashboard import (
    get_final_aegis_model,
    get_fitted_scaler,
    CLASS_LABELS,
)
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.inference.inference_engine import InferenceEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_final_checkpoint_loading():
    model, ckpt_path = get_final_aegis_model()
    assert isinstance(model, AegisQuantumAI), "Model must be an AegisQuantumAI instance."
    assert not model.training, "Model must be in eval() mode."

    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 647234, f"Expected 647,234 parameters, got {total_params}."


def test_fitted_scaler():
    scaler = get_fitted_scaler()
    assert scaler.mean_ is not None, "Scaler mean_ must be fitted."
    assert len(scaler.mean_) == 40, f"Expected 40 feature means, got {len(scaler.mean_)}."


def test_single_sample_inference():
    model, _ = get_final_aegis_model()
    scaler = get_fitted_scaler()

    raw_sample = np.random.randn(1, 40).astype(np.float32)
    scaled_sample = scaler.transform(raw_sample)

    model.eval()
    with torch.no_grad():
        tensor_x = torch.tensor(scaled_sample, dtype=torch.float32)
        logits = model(tensor_x)
        probs = torch.softmax(logits, dim=-1).numpy()[0]

    assert probs.shape == (5,), f"Expected shape (5,), got {probs.shape}."
    assert np.isclose(np.sum(probs), 1.0, atol=1e-5), "Probabilities must sum to 1.0."

    pred_class = int(np.argmax(probs))
    assert 0 <= pred_class < 5, f"Invalid class index {pred_class}."
    assert CLASS_LABELS[pred_class] in CLASS_LABELS, f"Invalid class label {CLASS_LABELS[pred_class]}."


def test_batch_csv_inference():
    model, _ = get_final_aegis_model()
    scaler = get_fitted_scaler()

    batch_raw = np.random.randn(20, 40).astype(np.float32)
    batch_scaled = scaler.transform(batch_raw)

    model.eval()
    with torch.no_grad():
        tensor_batch = torch.tensor(batch_scaled, dtype=torch.float32)
        logits = model(tensor_batch)
        probs = torch.softmax(logits, dim=-1).numpy()
        preds = np.argmax(probs, axis=-1)

    assert probs.shape == (20, 5), f"Expected shape (20, 5), got {probs.shape}."
    assert len(preds) == 20, "Batch predictions length must match input batch size."


def test_inference_engine_wrapper():
    ckpt_path = os.path.join("experiments", "task_9_13_final_locked", "checkpoints", "aegis_quantum_ai_base.pt")
    engine = InferenceEngine(checkpoint_or_model=ckpt_path, device="cpu", input_dim=40)

    res = engine.predict([0.0] * 40)
    assert "prediction" in res
    assert "label" in res
    assert "confidence" in res
    assert res["prediction"] in range(5)
