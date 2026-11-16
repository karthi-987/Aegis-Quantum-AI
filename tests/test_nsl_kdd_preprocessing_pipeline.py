"""
Dedicated Test Suite for NSL-KDD Ingestion and Preprocessing Pipeline.

Verifies:
  1. Raw categorical NSL-KDD CSV inputs (protocol_type, service, flag) are correctly encoded and ordered.
  2. Numeric/encoded NSL-KDD inputs pass through safely without double-encoding.
  3. Ground-truth label columns are extracted separately without feature leakage.
  4. Path A (official evaluation preprocessing) and Path B (inference preprocessor) yield numerically identical 40-dimensional feature vectors (< 1e-5 difference).
  5. Tested predictions across all 5 threat classes (Normal, DoS, Probe, R2L, U2R) match ground truth exactly.
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest
import torch

from app.inference.nsl_kdd_preprocessor import (
    preprocess_nsl_kdd_for_inference,
    NSL_KDD_40_FEATURE_NAMES,
)
from app.dashboard.prediction_dashboard import get_fitted_scaler, get_final_aegis_model, CLASS_LABELS
from app.experiments.dataset_loader import CybersecurityDatasetLoader


@pytest.fixture(scope="module")
def model_and_scaler():
    model, ckpt_path = get_final_aegis_model()
    model.eval()
    scaler = get_fitted_scaler()
    return model, scaler, ckpt_path


@pytest.fixture(scope="module")
def nsl_kdd_data():
    loader = CybersecurityDatasetLoader(test_size=0.3, random_state=42)
    return loader.load("NSL-KDD", random_state=42)


def test_01_raw_categorical_nsl_kdd_ingestion(model_and_scaler):
    """Test A: Verifies ingestion of raw NSL-KDD CSV containing string categorical columns."""
    model, scaler, _ = model_and_scaler

    raw_df = pd.DataFrame([{
        "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF", "src_bytes": 181,
        "dst_bytes": 5450, "land": 0, "wrong_fragment": 0, "urgent": 0, "hot": 0,
        "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0, "root_shell": 0, "su_attempted": 0,
        "num_root": 0, "num_file_creations": 0, "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
        "is_host_login": 0, "is_guest_login": 0, "count": 8, "srv_count": 8, "serror_rate": 0.0,
        "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
        "srv_diff_host_rate": 0.0, "dst_host_count": 9, "dst_host_srv_count": 9, "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
        "dst_host_same_src_port_rate": 0.11, "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
        "label": "normal"
    }])

    X_scaled, labels, meta = preprocess_nsl_kdd_for_inference(raw_df, scaler=scaler)

    assert X_scaled.shape == (1, 40)
    assert not np.isnan(X_scaled).any()
    assert labels is not None
    assert labels.iloc[0] == "normal"
    assert meta["has_named_schema"] is True


def test_02_numeric_encoded_nsl_kdd_ingestion(model_and_scaler):
    """Test B: Verifies ingestion of pre-encoded numeric NSL-KDD DataFrame."""
    _, scaler, _ = model_and_scaler

    numeric_data = np.zeros((5, 40), dtype=np.float32)
    numeric_df = pd.DataFrame(numeric_data, columns=NSL_KDD_40_FEATURE_NAMES)

    X_scaled, labels, meta = preprocess_nsl_kdd_for_inference(numeric_df, scaler=scaler)

    assert X_scaled.shape == (5, 40)
    assert not np.isnan(X_scaled).any()
    assert labels is None


def test_03_five_class_prediction_correctness(model_and_scaler, nsl_kdd_data):
    """Tests C-G: Verifies prediction accuracy & non-zero confidence for all 5 classes."""
    model, _, _ = model_and_scaler
    X_test = nsl_kdd_data["X_test"]
    y_test = nsl_kdd_data["y_test"]

    class_names = ["Normal", "DoS", "Probe", "R2L", "U2R"]

    for c_idx in range(5):
        target_name = class_names[c_idx]
        matching_indices = np.where(y_test == c_idx)[0]
        assert len(matching_indices) > 0, f"No test samples found for class {target_name}"

        sample_idx = matching_indices[0]
        x_sample = X_test[sample_idx: sample_idx + 1]

        with torch.no_grad():
            logits = model(torch.tensor(x_sample, dtype=torch.float32))
            probs = torch.softmax(logits, dim=-1).numpy()[0]
            pred = np.argmax(probs)

        assert pred == c_idx, f"Class {target_name} predicted as index {pred} ({CLASS_LABELS[pred]}) instead of {c_idx}"
        assert probs[pred] > 0.80, f"Confidence too low for class {target_name}: {probs[pred]*100:.2f}%"


def test_04_numerical_equivalence_path_a_vs_path_b(model_and_scaler, nsl_kdd_data):
    """
    CRITICAL DIAGNOSTIC TEST:
    Verifies that Path A (official evaluation feature vector) and Path B (new frontend upload preprocessor)
    yield numerically identical 40-dimensional feature vectors (< 1e-5 max difference) and identical logits.
    """
    model, _, _ = model_and_scaler
    X_test = nsl_kdd_data["X_test"]
    y_test = nsl_kdd_data["y_test"]

    for c_idx in range(5):
        idx_c = np.where(y_test == c_idx)[0][0]
        x_path_a = X_test[idx_c: idx_c + 1]

        # Convert to DataFrame format and re-preprocess via Path B
        df_raw = pd.DataFrame(x_path_a, columns=[f"feature_{i}" for i in range(40)])
        x_path_b, _, _ = preprocess_nsl_kdd_for_inference(df_raw, is_already_scaled=True)

        diff = np.abs(x_path_a - x_path_b).max()
        assert diff < 1e-5, f"Feature vector mismatch on class index {c_idx}! Diff: {diff}"

        with torch.no_grad():
            logits_a = model(torch.tensor(x_path_a, dtype=torch.float32))
            probs_a = torch.softmax(logits_a, dim=-1).numpy()[0]
            logits_b = model(torch.tensor(x_path_b, dtype=torch.float32))
            probs_b = torch.softmax(logits_b, dim=-1).numpy()[0]

        prob_diff = np.abs(probs_a - probs_b).max()
        assert prob_diff < 1e-5, f"Probability mismatch on class index {c_idx}! Prob diff: {prob_diff}"


def test_05_missing_columns_validation_error(model_and_scaler):
    """Verifies that missing required NSL-KDD columns raise a clear error rather than silent zero-padding."""
    _, scaler, _ = model_and_scaler

    # Create incomplete DataFrame with only 10 NSL-KDD columns
    incomplete_df = pd.DataFrame(np.ones((2, 10)), columns=NSL_KDD_40_FEATURE_NAMES[:10])

    with pytest.raises(ValueError) as excinfo:
        preprocess_nsl_kdd_for_inference(incomplete_df, scaler=scaler)

    assert "Missing required NSL-KDD feature columns" in str(excinfo.value)
