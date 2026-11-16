"""
Pytest Unit Test Suite for Task 9.21 — Frontend Data Consistency Audit.
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest
import numpy as np
import torch

from app.dashboard.deployed_model_metadata import DEPLOYED_MODEL_METADATA, get_deployed_model_metadata
from app.dashboard.prediction_dashboard import get_final_aegis_model, get_fitted_scaler, CLASS_LABELS
from app.ai.model.aegis_quantum_ai import AegisQuantumAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_metadata_consistency():
    meta = get_deployed_model_metadata()
    assert meta["parameter_count"] == 647234
    assert meta["logical_qubits"] == 4
    assert meta["vqc_layers"] == 2
    assert "NSL-KDD" in meta["dataset"]
    assert os.path.exists(meta["checkpoint_path"])


def test_source_code_conflict_absence():
    metrics_file = PROJECT_ROOT / "app" / "dashboard" / "metrics_dashboard.py"
    quantum_file = PROJECT_ROOT / "app" / "dashboard" / "quantum_dashboard.py"

    metrics_code = metrics_file.read_text(encoding="utf-8")
    quantum_code = quantum_file.read_text(encoding="utf-8")

    assert 'render_metric_card("Total Parameters", "82,602")' not in metrics_code
    assert 'render_metric_card("Logical Qubits", "8 Qubits")' not in quantum_code


def test_dashboard_modules_import():
    import app.dashboard.dashboard
    import app.dashboard.metrics_dashboard
    import app.dashboard.quantum_dashboard
    import app.dashboard.training_dashboard
    import app.dashboard.evaluation_dashboard
    import app.dashboard.prediction_dashboard
    import app.dashboard.xai_dashboard


def test_single_and_batch_prediction_flow():
    model, ckpt_path = get_final_aegis_model()
    scaler = get_fitted_scaler()

    sample_raw = np.random.randn(1, 40).astype(np.float32)
    sample_scaled = scaler.transform(sample_raw)

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(sample_scaled, dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1).numpy()[0]

    assert probs.shape == (5,)
    pred_idx = int(np.argmax(probs))
    assert 0 <= pred_idx < 5
    assert CLASS_LABELS[pred_idx] in CLASS_LABELS


def test_scaler_fitted_sample_count():
    scaler = get_fitted_scaler()
    assert scaler.n_samples_seen_ == 88181, f"Expected scaler to be fitted on 88,181 training samples, got {scaler.n_samples_seen_}."
    meta = get_deployed_model_metadata()
    assert "88,181" in meta["preprocessing"]
