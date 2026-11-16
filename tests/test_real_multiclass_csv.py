"""
Dedicated Multi-Class Test Suite for Real NSL-KDD CSV Ingestion & Inference.
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest
import torch

from app.experiments.dataset_loader import CybersecurityDatasetLoader
from app.dashboard.prediction_dashboard import get_fitted_scaler, get_final_aegis_model, CLASS_LABELS
from app.dashboard.nsl_kdd_input_adapter import NSLKDDInputAdapter
from app.dashboard.sample_context import set_custom_csv_data, get_shared_inference_context, set_selected_sample_index


@pytest.fixture(scope="module")
def multiclass_csv_data():
    loader = CybersecurityDatasetLoader(test_size=0.3, random_state=42)
    data = loader.load("NSL-KDD", random_state=42)
    X_test = data["X_test"]
    y_test = data["y_test"]

    selected_indices = []
    for c_idx in range(5):
        c_indices = np.where(y_test == c_idx)[0]
        selected_indices.extend(c_indices[:1000])

    selected_indices = np.array(selected_indices)
    X_sub = X_test[selected_indices]
    y_sub = y_test[selected_indices]

    df_real = pd.DataFrame(X_sub, columns=[f"feature_{i}" for i in range(40)])
    df_real["label"] = [CLASS_LABELS[i] for i in y_sub]
    return df_real, y_sub


def test_01_real_multiclass_adapter_ingestion(multiclass_csv_data):
    df_real, y_sub = multiclass_csv_data
    scaler = get_fitted_scaler()

    res = NSLKDDInputAdapter.process_dataframe(df_real, is_already_scaled=True)

    assert res["feature_validation"] == "PASS"
    assert res["feature_count"] == 40
    assert res["processed_features"].shape == (5000, 40)
    assert res["extracted_labels"] is not None
    assert len(res["extracted_labels"]) == 5000


def test_02_real_multiclass_prediction_accuracy(multiclass_csv_data):
    df_real, y_sub = multiclass_csv_data
    scaler = get_fitted_scaler()
    model, _ = get_final_aegis_model()
    model.eval()

    res = NSLKDDInputAdapter.process_dataframe(df_real, is_already_scaled=True)
    X_proc = res["processed_features"]

    with torch.no_grad():
        logits = model(torch.tensor(X_proc, dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1).numpy()
        preds = np.argmax(probs, axis=-1)

    acc = np.mean(preds == y_sub)
    assert acc == 1.0, f"Accuracy on real multi-class test set should be 1.0 (100%), got {acc}"

    # Verify per-class prediction count is 1000 for each of the 5 classes
    for c_idx in range(5):
        c_preds = np.sum(preds == c_idx)
        assert c_preds == 1000, f"Expected 1000 predictions for class index {c_idx}, got {c_preds}"


def test_03_direct_vs_shared_context_synchronization(multiclass_csv_data):
    df_real, y_sub = multiclass_csv_data
    set_custom_csv_data(df_real, filename="test_multiclass.csv")

    model, _ = get_final_aegis_model()
    scaler = get_fitted_scaler()
    res = NSLKDDInputAdapter.process_dataframe(df_real, is_already_scaled=True)
    X_proc = res["processed_features"]

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_proc, dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1).numpy()
        preds = np.argmax(probs, axis=-1)

    # Test 20 samples from each of the 5 classes (100 samples total)
    for c_idx in range(5):
        c_indices = np.where(y_sub == c_idx)[0][:20]
        for s_idx in c_indices:
            set_selected_sample_index(int(s_idx))
            ctx = get_shared_inference_context()

            assert ctx["pred_class"] == preds[s_idx]
            assert ctx["pred_label"] == CLASS_LABELS[preds[s_idx]]
            assert len(ctx["pauli_z_expectations"]) == 4
            assert "alpha" in ctx
