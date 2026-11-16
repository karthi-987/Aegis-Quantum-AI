"""
Pytest Unit Test Suite for Task 9.21 — Shared Sample Context & Dynamic Quantum Telemetry.
Verifies single-source sample synchronization across Prediction, XAI, and Quantum dashboards.
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
import torch

from app.dashboard.sample_context import (
    initialize_sample_context,
    get_selected_sample_index,
    set_selected_sample_index,
    set_custom_csv_data,
    clear_custom_csv_data,
    get_active_sample_info,
    get_shared_inference_context,
)
from app.dashboard.prediction_dashboard import get_final_aegis_model, get_fitted_scaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_shared_sample_context_lifecycle():
    initialize_sample_context()
    set_selected_sample_index(100)
    assert get_selected_sample_index() == 100

    raw_x, label, idx, max_idx = get_active_sample_info()
    assert idx == 100
    assert "Sample #100" in label
    assert raw_x.shape == (1, 40)
    assert max_idx == 37791


def test_shared_inference_execution():
    set_selected_sample_index(50)
    ctx = get_shared_inference_context()

    assert ctx["sample_index"] == 50
    assert "Sample #50" in ctx["sample_label"]
    assert ctx["sample_tensor"].shape == (1, 40)
    assert 0 <= ctx["pred_class"] < 5
    assert 0.0 <= ctx["confidence"] <= 1.0

    # Quantum telemetry assertion
    assert len(ctx["pauli_z_expectations"]) == 4
    for z_val in ctx["pauli_z_expectations"]:
        assert -1.0 <= z_val <= 1.0

    # RHF Fusion telemetry assertion
    assert 0.0 <= ctx["alpha"] <= 1.0
    assert 0.0 <= ctx["c_contrib"] <= 1.0
    assert 0.0 <= ctx["q_contrib"] <= 1.0
    assert -1.0 <= ctx["bias_score"] <= 1.0
    assert ctx["bias_label"] in ("Quantum Preferred", "Classical Preferred")


def test_sample_change_updates_telemetry_dynamically():
    set_selected_sample_index(10)
    ctx1 = get_shared_inference_context()

    set_selected_sample_index(200)
    ctx2 = get_shared_inference_context()

    assert ctx1["sample_index"] == 10
    assert ctx2["sample_index"] == 200
    assert not np.array_equal(ctx1["raw_x"], ctx2["raw_x"]), "Raw sample features must change between different sample indices."


def test_absence_of_static_quantum_telemetry():
    q_file = PROJECT_ROOT / "app" / "dashboard" / "quantum_dashboard.py"
    code = q_file.read_text(encoding="utf-8")

    # Assert no hardcoded static quantum telemetry values remain
    assert "[0.8245, -0.4512, 0.6128, -0.1294]" not in code, "Found hardcoded Pauli-Z expectations in quantum_dashboard.py."
    assert '"0.5820"' not in code, "Found hardcoded fusion weight alpha in quantum_dashboard.py."
    assert '"+0.0820 (Quantum Preferred)"' not in code, "Found hardcoded quantum bias score in quantum_dashboard.py."


def test_custom_csv_upload_context():
    np.random.seed(42)
    dummy_df = pd.DataFrame(np.random.randn(5, 40), columns=[f"feat_{i}" for i in range(40)])
    set_custom_csv_data(dummy_df, filename="test_upload.csv")

    assert get_selected_sample_index() == 0
    raw_x, label, idx, max_idx = get_active_sample_info()
    assert "test_upload.csv" in label
    assert max_idx == 4

    clear_custom_csv_data()
    assert get_selected_sample_index() == 0
    _, label_reset, _, _ = get_active_sample_info()
    assert "NSL-KDD" in label_reset
