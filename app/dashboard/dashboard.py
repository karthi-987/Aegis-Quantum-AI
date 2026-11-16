"""
Main Interactive Streamlit Dashboard for Aegis Quantum AI (Task 5.5).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Interactive Research & SOC Analyst Dashboard:
Provides web visualization suite for inspecting training telemetry, post-training evaluation,
live real-time threat predictions, XAI feature explanations, and variational quantum circuit stats.
Launch using: streamlit run app/dashboard/dashboard.py
"""

import os
import sys
from pathlib import Path

# Add project root directory to sys.path for Streamlit script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.dashboard.layout import DashboardLayout
from app.dashboard.components import render_sidebar_navigation
from app.dashboard.dashboard_utils import get_available_experiments, load_saved_experiment
from app.dashboard.training_dashboard import render_training_dashboard
from app.dashboard.evaluation_dashboard import render_evaluation_dashboard
from app.dashboard.prediction_dashboard import render_prediction_dashboard
from app.dashboard.xai_dashboard import render_xai_dashboard
from app.dashboard.quantum_dashboard import render_quantum_dashboard
from app.dashboard.metrics_dashboard import render_metrics_dashboard


def main() -> None:
    """Main Streamlit application entry point."""
    # 1. Setup Page Layout & Themes
    DashboardLayout.setup_page()

    # 2. Render Sidebar Navigation & Theme Selector
    selected_tab = render_sidebar_navigation()

    # 3. Global Active Analysis Sample Selector in Sidebar
    st.sidebar.divider()
    st.sidebar.subheader("🎯 Active Analysis Sample")
    from app.dashboard.sample_context import (
        initialize_sample_context,
        get_selected_sample_index,
        set_selected_sample_index,
        get_active_sample_info,
        clear_custom_csv_data,
    )
    initialize_sample_context()
    _, label_str, curr_idx, max_idx = get_active_sample_info()

    new_idx = st.sidebar.number_input(
        f"Sample Index (0 - {max_idx})",
        min_value=0,
        max_value=max_idx,
        value=curr_idx,
        step=1,
        key="global_active_sample_index_input",
    )
    if new_idx != curr_idx:
        set_selected_sample_index(new_idx)
        st.rerun()

    st.sidebar.caption(f"Active: `{label_str}`")

    if "Uploaded CSV" in label_str:
        if st.sidebar.button("Reset to NSL-KDD Benchmark Set"):
            clear_custom_csv_data()
            st.rerun()

    # 4. Experiment Selector in Sidebar
    st.sidebar.divider()
    st.sidebar.subheader("📁 Saved Experiments")
    exp_list = get_available_experiments(base_dir="results/experiments")

    exp_data = None
    if exp_list:
        selected_exp = st.sidebar.selectbox("Select Experiment Run", exp_list)
        if selected_exp:
            exp_dir = os.path.join("results/experiments", selected_exp)
            exp_data = load_saved_experiment(exp_dir)
    else:
        st.sidebar.info("No saved experiments found in results/experiments. Displaying demonstration telemetry.")

    # 4. Render Main Page Header
    DashboardLayout.render_header()

    # 5. Route to Selected Navigation Tab
    if selected_tab == "Overview & Metrics":
        render_metrics_dashboard(exp_data=exp_data)
    elif selected_tab == "Training Telemetry":
        render_training_dashboard(exp_data=exp_data)
    elif selected_tab == "Evaluation & ROC":
        render_evaluation_dashboard(exp_data=exp_data)
    elif selected_tab == "Threat Prediction":
        render_prediction_dashboard()
    elif selected_tab == "Explainable AI (XAI)":
        render_xai_dashboard()
    elif selected_tab == "Quantum Circuit Telemetry":
        render_quantum_dashboard(exp_data=exp_data)


if __name__ == "__main__":
    main()
