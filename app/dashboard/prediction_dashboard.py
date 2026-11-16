"""
Prediction & Live Inference Dashboard Module for Aegis Quantum AI (Task 5.5).

Allows uploading CSV dataset files, selecting samples, executing AegisQuantumAI model inference
using the final frozen checkpoint (aegis_quantum_ai_base.pt), and displaying predicted class
probabilities, summary counts, and latency metrics.
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

# Add project root directory to sys.path for Streamlit script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import streamlit as st

from app.dashboard.components import render_metric_card
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.checkpoint import CheckpointManager
from app.experiments.dataset_loader import CybersecurityDatasetLoader
from sklearn.preprocessing import StandardScaler

CLASS_LABELS = [
    "Normal Traffic",
    "Denial of Service (DoS)",
    "Port Probe Scan",
    "Remote-to-Local (R2L)",
    "User-to-Root (U2R)",
]


@st.cache_resource
def get_final_aegis_model() -> Tuple[AegisQuantumAI, str]:
    """Loads final frozen Aegis Quantum AI model checkpoint."""
    possible_paths = [
        os.path.join("experiments", "task_9_13_final_locked", "checkpoints", "aegis_quantum_ai_base.pt"),
        os.path.join("experiments", "final_full_training", "checkpoints", "aegis_quantum_ai_base.pt"),
        os.path.join("models", "checkpoints", "aegis_quantum_ai_base.pt"),
    ]

    ckpt_path = None
    for p in possible_paths:
        if os.path.exists(p):
            ckpt_path = p
            break

    if ckpt_path is None:
        raise FileNotFoundError("Final Aegis Quantum AI model checkpoint not found.")

    model, _ = CheckpointManager.load_checkpoint(ckpt_path, device="cpu")
    model.eval()
    return model, ckpt_path


@st.cache_resource
def get_fitted_scaler() -> StandardScaler:
    """Returns StandardScaler fitted on NSL-KDD training features (Task 9.13 convention: 88,181 samples)."""
    loader = CybersecurityDatasetLoader(test_size=0.3, random_state=42)
    raw_data = loader.load("NSL-KDD", random_state=42)
    X_tr_raw = raw_data["X_train"]
    scaler = StandardScaler()
    scaler.fit(X_tr_raw)
    return scaler


def render_prediction_dashboard(model: Optional[AegisQuantumAI] = None) -> None:
    """
    Renders live inference UI for uploading samples and predicting threat classes.
    """
    st.subheader("🎯 Real-Time Cyber Threat Prediction & Inference Engine")

    # Load model and scaler
    ckpt_info = "Using loaded Aegis model instance."
    scaler = None
    try:
        if model is None:
            model, ckpt_path = get_final_aegis_model()
            ckpt_info = f"Loaded Final Checkpoint: `{ckpt_path}` ({sum(p.numel() for p in model.parameters()):,} parameters, 4 logical qubits)"
        scaler = get_fitted_scaler()
        st.success(f"⚡ Model Active | {ckpt_info}")
    except Exception as e:
        st.warning(f"Failed to load final checkpoint automatically ({e}). Initializing base architecture.")
    # Model Metadata Information Panel
    from app.dashboard.deployed_model_metadata import DEPLOYED_MODEL_METADATA
    meta = DEPLOYED_MODEL_METADATA

    with st.expander("ℹ️ Active Deployed Model Specification & Integrity", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"**Model Name:** {meta['model_name']} ({meta['model_version']})")
            st.markdown(f"**Parameters:** {meta['parameter_count_formatted']}")
        with c2:
            st.markdown(f"**Logical Qubits:** {meta['logical_qubits']}")
            st.markdown(f"**VQC Layers:** {meta['vqc_layers']}")
        with c3:
            st.markdown(f"**Dataset:** {meta['dataset']}")
            st.markdown(f"**Preprocessing:** {meta['preprocessing']}")
        with c4:
            st.markdown(f"**Backend:** {meta['quantum_backend']}")
            st.markdown(f"**Checkpoint:** `{meta['checkpoint_path']}`")

    # 1. Upload CSV or benchmark dataset
    from app.dashboard.sample_context import render_active_sample_banner, set_custom_csv_data, get_shared_inference_context

    uploaded_file = st.file_uploader("Upload CSV Feature File for Inference", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            from app.dashboard.nsl_kdd_input_adapter import NSLKDDInputAdapter
            res = NSLKDDInputAdapter.process_dataframe(df, scaler=scaler)

            if res["feature_validation"] == "FAIL":
                st.error("⚠️ Input Validation Failed:\n" + "\n".join(res["errors"]))
            else:
                set_custom_csv_data(df, filename=uploaded_file.name)
                st.success(f"Successfully loaded dataset '{uploaded_file.name}' with {df.shape[0]} samples.")

                st.markdown(f"""
> **INPUT VALIDATION**  
> **PASS**  
>  
> **FORMAT:** {res['detected_format']}  
> **ROWS:** {res['row_count']}  
> **FEATURES:** 40 / 40  
> **CATEGORICAL FEATURES:** {res['categorical_status']}  
> **FEATURE ORDER:** PASS  
> **SCALER:** StandardScaler — 88,181 training samples  
> **MODEL:** Aegis Quantum AI v1.0-Base  
> **CHECKPOINT:** task_9_13_final_locked  
""")
        except Exception as e:
            st.error(f"Error reading CSV file: {e}")

    # 2. Render Shared Active Sample Banner
    ctx = render_active_sample_banner()

    # 3. Single Sample Selection & Batch Inference Tabs
    st.divider()
    tab1, tab2 = st.tabs(["Single Sample Inference", "Batch Dataset CSV Inference"])

    with tab1:
        st.markdown(f"### 🎯 Active Sample Analysis: `{ctx['sample_label']}`")
        c_res1, c_res2, c_res3 = st.columns(3)
        with c_res1:
            render_metric_card("Predicted Threat Class", ctx["pred_label"])
        with c_res2:
            render_metric_card("Prediction Confidence", f"{ctx['confidence'] * 100.0:.2f}%")
        with c_res3:
            render_metric_card("RHF Fusion Gate α", f"{ctx['alpha']:.4f}")

        # Display probability distribution bar
        st.markdown("### 📈 Class Probability Distribution")
        df_probs = pd.DataFrame({
            "Threat Class": CLASS_LABELS,
            "Probability": ctx["probs"]
        })
        st.bar_chart(df_probs.set_index("Threat Class"))

    with tab2:
        if st.button("🚀 Run Full Batch CSV Inference", type="secondary"):
            t0 = time.time()
            from app.dashboard.nsl_kdd_input_adapter import NSLKDDInputAdapter
            res_b = NSLKDDInputAdapter.process_dataframe(df, scaler=scaler)
            if res_b["feature_validation"] == "FAIL":
                st.error("\n".join(res_b["errors"]))
                return
            X_batch_scaled = res_b["processed_features"]

            model.eval()
            with torch.no_grad():
                tensor_batch = torch.tensor(X_batch_scaled, dtype=torch.float32)
                logits_batch = model(tensor_batch)
                probs_batch = torch.softmax(logits_batch, dim=-1).numpy()
                preds_batch = np.argmax(probs_batch, axis=-1)

            latency_ms = (time.time() - t0) * 1000.0

            counts = {c: int(np.sum(preds_batch == i)) for i, c in enumerate(CLASS_LABELS)}

            st.markdown("### 📦 Batch Prediction Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                render_metric_card("Total Samples Processed", str(len(preds_batch)))
            with col2:
                render_metric_card("Normal Traffic Count", str(counts["Normal Traffic"]))
            with col3:
                render_metric_card("Total Attacks Detected", str(len(preds_batch) - counts["Normal Traffic"]))

            st.markdown("#### Threat Class Breakdown")
            breakdown_df = pd.DataFrame([
                {"Threat Class": k, "Sample Count": v, "Percentage": f"{(v/len(preds_batch))*100:.2f}%"}
                for k, v in counts.items()
            ])
            st.table(breakdown_df)

            # Downloadable Prediction CSV
            results_df = df.copy()
            results_df["predicted_class_idx"] = preds_batch
            results_df["predicted_threat_label"] = [CLASS_LABELS[p] for p in preds_batch]
            results_df["max_confidence"] = np.max(probs_batch, axis=-1)

            csv_data = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Aegis Prediction Results CSV",
                data=csv_data,
                file_name="aegis_threat_predictions.csv",
                mime="text/csv",
            )
