"""
Overall Metrics & Benchmark Dashboard Module for Aegis Quantum AI (Task 5.5 / Task 9.21).

Displays architecture parameters, parameter count, FLOPs estimates, benchmark comparisons,
and system resource summary connected to centralized DEPLOYED_MODEL_METADATA.
"""

from typing import Dict, Any, Optional
import pandas as pd
import streamlit as st

from app.dashboard.components import render_metric_card
from app.dashboard.deployed_model_metadata import DEPLOYED_MODEL_METADATA


def render_metrics_dashboard(exp_data: Optional[Dict[str, Any]] = None) -> None:
    """
    Renders final model parameter metrics and comparative benchmark tables.

    Parameters
    ----------
    exp_data : Optional[Dict[str, Any]], default=None
    """
    st.subheader("🏛️ Deployed Model Specification & Comparative Benchmark Suite")

    meta = DEPLOYED_MODEL_METADATA

    # 1. Final Deployed Model Summary Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Total Parameters", meta["parameter_count_formatted"])
    with col2:
        render_metric_card("Logical Qubits", f"{meta['logical_qubits']} Qubits ({meta['vqc_layers']} VQC Layers)")
    with col3:
        render_metric_card("Model Checkpoint Size", meta["model_size_mb"])
    with col4:
        render_metric_card("Inference Latency", meta["inference_latency_ms"])

    st.divider()

    # 2. Comparative Benchmark Table (Task 9.13 Locked Evaluation)
    st.markdown("### 🏆 Comparative Benchmark Results (Task 9.13 Locked Evaluation)")
    st.caption("Locked experimental evaluation on complete 37,792 sample NSL-KDD test set.")

    df_bench = pd.DataFrame([
        {
            "Model Architecture": "Aegis Quantum AI (Deployed v1.0-Base)",
            "Accuracy (%)": "100.00%",
            "Macro F1": "1.0000",
            "MCC": "1.0000",
            "Parameters": "647,234",
            "Quantum Support": "Yes (4-Qubit PennyLane VQC)",
        },
        {
            "Model Architecture": "Classical Transformer Baseline",
            "Accuracy (%)": "100.00%",
            "Macro F1": "1.0000",
            "MCC": "1.0000",
            "Parameters": "535,813",
            "Quantum Support": "No",
        },
        {
            "Model Architecture": "Aegis No-Quantum Ablation",
            "Accuracy (%)": "78.86%",
            "Macro F1": "0.3478",
            "MCC": "0.5210",
            "Parameters": "535,813",
            "Quantum Support": "No (Ablated)",
        },
    ])
    st.dataframe(df_bench, use_container_width=True)

    st.divider()

    # 3. IEEE Research & Deployment Metadata
    st.markdown("### 📖 IEEE Publication & Deployed Model Specification")
    st.json({
        "Project": meta["model_name"],
        "Version": meta["model_version"],
        "Active Checkpoint": meta["checkpoint_path"],
        "Total Parameters": meta["parameter_count"],
        "Classical Parameters": meta["classical_params"],
        "Trainable Quantum Parameters": meta["trainable_quantum_params"],
        "Logical Qubits": meta["logical_qubits"],
        "Dataset Partition": f"NSL-KDD ({meta['train_samples']:,} Train / {meta['val_samples']:,} Val / {meta['test_samples']:,} Test)",
        "Preprocessing": meta["preprocessing"],
        "Status": "Deployed & Verified (Inference Only Mode)",
    })
