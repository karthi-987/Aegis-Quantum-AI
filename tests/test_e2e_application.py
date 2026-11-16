"""
Pytest Unit Test Suite for End-to-End Aegis Quantum AI Application Testing.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from app.main import app
from app.dashboard.prediction_dashboard import get_final_aegis_model, get_fitted_scaler, CLASS_LABELS
from app.ai.model.checkpoint import CheckpointManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_e2e_model_loading():
    model, ckpt_path = get_final_aegis_model()
    assert model is not None, "Model must be instantiated."
    assert not model.training, "Model must be in eval() mode."

    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 647234, f"Expected 647,234 parameters, got {total_params}."


def test_e2e_streamlit_prediction_flow():
    model, _ = get_final_aegis_model()
    scaler = get_fitted_scaler()

    sample_raw = np.random.randn(1, 40).astype(np.float32)
    sample_scaled = scaler.transform(sample_raw)

    logits = model(torch.tensor(sample_scaled, dtype=torch.float32))
    probs = torch.softmax(logits, dim=-1).detach().numpy()[0]

    assert probs.shape == (5,), f"Expected 5 class probabilities, got {probs.shape}."
    assert np.isclose(np.sum(probs), 1.0, atol=1e-5), "Probabilities must sum to 1.0."

    pred_idx = int(np.argmax(probs))
    assert 0 <= pred_idx < 5, f"Invalid predicted index {pred_idx}."
    assert CLASS_LABELS[pred_idx] in CLASS_LABELS, f"Invalid label {CLASS_LABELS[pred_idx]}."


def test_e2e_fastapi_endpoints():
    import asyncio
    from app.api.v1.prediction import predict_single, predict_batch, prediction_status, SinglePredictionRequest, BatchPredictionRequest

    # Status
    res_status = asyncio.run(prediction_status())
    assert res_status.success == True

    # Single prediction
    res_single = asyncio.run(predict_single(SinglePredictionRequest(features=[0.0] * 40)))
    assert res_single.success == True
    assert "prediction" in res_single.data
    assert "label" in res_single.data
    assert "confidence" in res_single.data

    # Batch prediction
    res_batch = asyncio.run(predict_batch(BatchPredictionRequest(samples=[[0.0] * 40] * 3)))
    assert res_batch.success == True
    assert len(res_batch.data) == 3


def test_e2e_error_handling():
    import asyncio
    from fastapi import HTTPException
    from app.api.v1.prediction import predict_single, SinglePredictionRequest

    with pytest.raises(HTTPException):
        asyncio.run(predict_single(SinglePredictionRequest(features=[0.0] * 10)))


def test_e2e_frozen_artifact_integrity():
    frozen_dirs = [
        PROJECT_ROOT / "experiments" / "task_9_13_final_locked",
        PROJECT_ROOT / "experiments" / "task_9_14_final_forensic",
        PROJECT_ROOT / "experiments" / "task_9_15_generalization",
        PROJECT_ROOT / "experiments" / "task_9_16_ieee_evidence",
        PROJECT_ROOT / "paper" / "final_submission",
    ]
    for d in frozen_dirs:
        assert d.exists(), f"Frozen evidence directory {d} missing."
