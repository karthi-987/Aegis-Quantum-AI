"""
Dashboard Layout Module for Aegis Quantum AI (Task 5.5).

Coordinates multi-tab navigation layout containers and CSS theme injection.
"""

import streamlit as st
from app.dashboard.theme import get_custom_css
from app.dashboard.components import render_header_banner, render_sidebar_navigation


class DashboardLayout:
    """Dashboard Page Layout Manager."""

    @staticmethod
    def setup_page() -> None:
        """Sets up Streamlit page configuration and custom CSS styling."""
        st.set_page_config(
            page_title="Aegis Quantum AI — Research Dashboard",
            page_icon="🛡️",
            layout="wide",
            initial_sidebar_state="expanded",
        )

        theme_mode = st.session_state.get("theme_mode", "dark")
        st.markdown(get_custom_css(theme_mode=theme_mode), unsafe_allow_html=True)

    @staticmethod
    def render_header() -> None:
        """Renders top header banner."""
        render_header_banner()
