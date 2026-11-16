"""
Quantum Circuit Telemetry Dashboard Module for Aegis Quantum AI (Task 5.5 / Task 9.21).

Displays Quantum Feature Encoder (QFE), Variational Quantum Circuit (VQC), logical qubit count,
circuit depth, variational parameters, execution latency, expectation values, and fusion gate weights
connected to centralized DEPLOYED_MODEL_METADATA.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.dashboard.components import render_metric_card
from app.dashboard.deployed_model_metadata import DEPLOYED_MODEL_METADATA


def render_quantum_dashboard(exp_data: Optional[Dict[str, Any]] = None) -> None:
    """
    Renders live quantum circuit statistics and state expectation visualizations for active analysis sample.

    Parameters
    ----------
    exp_data : Optional[Dict[str, Any]], default=None
    """
    st.subheader("⚛️ Variational Quantum Circuit (VQC) Telemetry & Qubit Execution")

    meta = DEPLOYED_MODEL_METADATA

    # 1. Render Active Analysis Sample Banner & Get Shared Inference Context
    from app.dashboard.sample_context import render_active_sample_banner, get_shared_inference_context
    ctx = render_active_sample_banner()

    # 2. Quantum Architecture Summary Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Logical Qubits", f"{meta['logical_qubits']} Qubits")
    with col2:
        render_metric_card("VQC Circuit Depth", f"{meta['vqc_layers']} Layers")
    with col3:
        render_metric_card("Trainable Quantum Params (θ)", f"{meta['trainable_quantum_params']} Angles")
    with col4:
        render_metric_card("Quantum Backend", meta["quantum_backend"])

    st.divider()

    # 3. Live Pauli-Z Expectation Values Bar Chart (4 Logical Qubits)
    st.markdown(f"### 📊 Live Qubit Pauli-Z Expectation Values ⟨Z_i⟩ ({meta['logical_qubits']} Logical Qubits)")
    st.caption(f"Calculated from live forward pass on `{ctx['sample_label']}`.")

    qubits = [f"Qubit {i}" for i in range(meta["logical_qubits"])]
    expectations = [round(float(v), 4) for v in ctx["pauli_z_expectations"]]

    df_exp = pd.DataFrame({"Qubit": qubits, "Expectation Value ⟨Z⟩": expectations})

    fig = px.bar(
        df_exp,
        x="Qubit",
        y="Expectation Value ⟨Z⟩",
        color="Expectation Value ⟨Z⟩",
        color_continuous_scale="RdBu",
        title=f"Pauli-Z Expectation Values for {ctx['sample_label']} ({meta['logical_qubits']} Logical Qubits)",
    )
    fig.update_layout(template="plotly_dark", margin=dict(l=40, r=40, t=50, b=40))
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # 4. Live Encoding & Fusion Gate Statistics
    st.markdown("### 🔀 Residual Hybrid Fusion (RHF) Gate Weight α")
    st.info("The Sigmoid Fusion Gate α dynamically balances classical Transformer features vs quantum VQC features.")

    col_gate1, col_gate2, col_gate3, col_gate4 = st.columns(4)
    with col_gate1:
        render_metric_card("Classical Contribution", f"{ctx['c_contrib'] * 100.0:.2f}%")
    with col_gate2:
        render_metric_card("Quantum Contribution", f"{ctx['q_contrib'] * 100.0:.2f}%")
    with col_gate3:
        render_metric_card("Fusion Weight α", f"{ctx['alpha']:.4f}")
    with col_gate4:
        render_metric_card("Quantum Bias Score", f"{ctx['bias_score']:+.4f} ({ctx['bias_label']})")
