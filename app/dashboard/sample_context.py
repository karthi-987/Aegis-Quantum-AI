"""
Centralized Sample Analysis Context & Shared Model Execution Manager (Task 9.21).

Manages single shared sample selection across Prediction, XAI, and Quantum Telemetry dashboards.
Ensures zero sample mismatch and single-source forward pass execution.
"""

from typing import Dict, Any, Optional, Tuple
import os
import hashlib
import numpy as np
import pandas as pd
import torch
import streamlit as st

from app.dashboard.prediction_dashboard import get_final_aegis_model, get_fitted_scaler, CLASS_LABELS
from app.experiments.dataset_loader import CybersecurityDatasetLoader

TOTAL_NSL_KDD_TEST_SAMPLES = 37792


@st.cache_data
def load_nsl_kdd_test_partition():
    """Loads raw NSL-KDD test set partition."""
    loader = CybersecurityDatasetLoader(test_size=0.3, random_state=42)
    raw_data = loader.load("NSL-KDD", random_state=42)
    return raw_data["X_test"], raw_data["y_test"]


def initialize_sample_context() -> None:
    """Initializes session state keys for active sample context."""
    if "selected_sample_index" not in st.session_state:
        st.session_state["selected_sample_index"] = 0
    if "custom_csv_df" not in st.session_state:
        st.session_state["custom_csv_df"] = None
    if "custom_csv_filename" not in st.session_state:
        st.session_state["custom_csv_filename"] = ""


def get_selected_sample_index() -> int:
    """Returns current active sample index."""
    initialize_sample_context()
    return int(st.session_state["selected_sample_index"])


def set_selected_sample_index(index: int) -> None:
    """Sets current active sample index."""
    initialize_sample_context()
    st.session_state["selected_sample_index"] = max(0, int(index))


def set_custom_csv_data(df: pd.DataFrame, filename: str = "Uploaded CSV") -> None:
    """Registers user-uploaded custom CSV dataset for shared sample analysis."""
    initialize_sample_context()
    st.session_state["custom_csv_df"] = df
    st.session_state["custom_csv_filename"] = filename
    st.session_state["selected_sample_index"] = 0


def clear_custom_csv_data() -> None:
    """Resets shared context back to NSL-KDD benchmark test set."""
    initialize_sample_context()
    st.session_state["custom_csv_df"] = None
    st.session_state["custom_csv_filename"] = ""
    st.session_state["selected_sample_index"] = 0


def get_active_sample_info() -> Tuple[np.ndarray, str, int, int]:
    """
    Retrieves active 1x40 raw feature vector, sample label string, current index, and max index.

    Returns
    -------
    Tuple[np.ndarray, str, int, int]
        - Raw feature array of shape (1, 40)
        - Source label string
        - Current sample index
        - Max valid sample index
    """
    initialize_sample_context()
    idx = get_selected_sample_index()

    custom_df = st.session_state.get("custom_csv_df")
    if custom_df is not None and isinstance(custom_df, pd.DataFrame) and len(custom_df) > 0:
        max_idx = len(custom_df) - 1
        idx = min(idx, max_idx)
        fname = st.session_state.get("custom_csv_filename", "Uploaded CSV")

        from app.inference.nsl_kdd_preprocessor import preprocess_nsl_kdd_for_inference
        # Use authoritative NSL-KDD preprocessor
        scaler = get_fitted_scaler()
        X_scaled_all, extracted_gt, _ = preprocess_nsl_kdd_for_inference(custom_df, scaler=scaler)
        raw_x = X_scaled_all[idx : idx + 1]
        label = f"Uploaded CSV ({fname}) — Row #{idx}"
        return raw_x, label, idx, max_idx
    else:
        X_test_raw, _ = load_nsl_kdd_test_partition()
        max_idx = TOTAL_NSL_KDD_TEST_SAMPLES - 1
        idx = min(idx, max_idx)
        raw_x = X_test_raw[idx : idx + 1].astype(np.float32)
        label = f"NSL-KDD Test Sample #{idx}"
        return raw_x, label, idx, max_idx


def get_shared_inference_context() -> Dict[str, Any]:
    """
    Executes single forward pass for the active analysis sample and caches result.

    Returns
    -------
    Dict[str, Any]
        Shared inference context containing model, scaler, raw/scaled samples,
        predictions, Pauli-Z expectations, and RHF fusion gate telemetry.
    """
    raw_x, sample_label, idx, max_idx = get_active_sample_info()

    # Load shared model and scaler
    model, ckpt_path = get_final_aegis_model()
    scaler = get_fitted_scaler()

    scaled_x = raw_x
    sample_tensor = torch.tensor(scaled_x, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        logits, probs, metadata, intermediate = model(
            sample_tensor, return_intermediate=True, return_metadata=True
        )

    probs_np = probs[0].cpu().numpy()
    pred_class = int(np.argmax(probs_np))
    confidence = float(probs_np[pred_class])

    # Extract Stage 5 VQC Pauli-Z Expectation Values (1, 4)
    q_features_tensor = intermediate["stage5_quantum_features"]
    pauli_z_expectations = q_features_tensor[0].detach().cpu().numpy().flatten().tolist()

    # Extract Stage 6 RHF Fusion Gate Metadata
    fusion_meta = intermediate.get("fusion_metadata", {})
    c_contrib = float(fusion_meta.get("classical_contribution", 0.5))
    q_contrib = float(fusion_meta.get("quantum_contribution", 0.5))
    alpha = c_contrib
    bias_score = q_contrib - c_contrib
    bias_label = "Quantum Preferred" if q_contrib > c_contrib else "Classical Preferred"

    return {
        "model": model,
        "scaler": scaler,
        "sample_index": idx,
        "max_sample_index": max_idx,
        "sample_label": sample_label,
        "raw_x": raw_x,
        "scaled_x": scaled_x,
        "sample_tensor": sample_tensor,
        "logits": logits,
        "probs": probs_np,
        "pred_class": pred_class,
        "pred_label": CLASS_LABELS[pred_class],
        "confidence": confidence,
        "pauli_z_expectations": pauli_z_expectations,
        "alpha": alpha,
        "c_contrib": c_contrib,
        "q_contrib": q_contrib,
        "bias_score": bias_score,
        "bias_label": bias_label,
        "intermediate": intermediate,
    }


def render_active_sample_banner() -> Dict[str, Any]:
    """Renders standardized active analysis sample banner across all dashboards."""
    ctx = get_shared_inference_context()

    st.markdown(
        f"📌 **ACTIVE ANALYSIS SAMPLE**: `{ctx['sample_label']}` | "
        f"**Prediction**: `{ctx['pred_label']}` | "
        f"**Confidence**: `{ctx['confidence'] * 100.0:.2f}%`"
    )
    return ctx
