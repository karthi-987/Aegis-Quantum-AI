"""
Dashboard UI Components Module for Aegis Quantum AI (Task 5.5).

Provides metric cards, header banners, sidebar navigators, download buttons, and status indicators.
"""

from typing import Dict, Any, Optional, List
import streamlit as st


def render_header_banner(title: str = "Aegis Quantum AI", subtitle: str = "Hybrid Quantum-Classical Threat Intelligence Platform") -> None:
    """Renders top header banner HTML block."""
    st.markdown(
        f"""
        <div class="header-banner">
            <h1 style="color: #38bdf8; margin: 0;">🛡️ {title}</h1>
            <p style="color: #94a3b8; font-size: 16px; margin-top: 6px; margin-bottom: 0;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title: str, value: str, delta: Optional[str] = None) -> None:
    """Renders HTML metric card."""
    delta_html = f'<div style="color: #4ade80; font-size: 12px; margin-top: 4px;">▲ {delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_navigation() -> str:
    """
    Renders sidebar navigation controls and theme mode toggle.

    Returns
    -------
    str
        Selected navigation tab name string.
    """
    st.sidebar.title("⚡ Navigation")
    tab_choices = [
        "Overview & Metrics",
        "Training Telemetry",
        "Evaluation & ROC",
        "Threat Prediction",
        "Explainable AI (XAI)",
        "Quantum Circuit Telemetry",
    ]
    selected_tab = st.sidebar.radio("Go to:", tab_choices)

    st.sidebar.divider()
    st.sidebar.subheader("🎨 Display Theme")
    theme_mode = st.sidebar.selectbox("Theme Mode", ["Dark Cyberpunk", "Light Clean"])
    st.session_state["theme_mode"] = "light" if theme_mode == "Light Clean" else "dark"

    return selected_tab
