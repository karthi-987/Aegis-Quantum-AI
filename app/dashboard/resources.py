"""
Resources & Styling Token Module for Aegis Quantum AI Dashboard (Task 7.4).

Defines DashboardResources holding color palettes, icon unicode glyphs, fonts, and UI tokens.
"""

from typing import Dict, Any


class DashboardResources:
    """
    UI Assets, Icon Glyphs, and Token Registry for Aegis MLOps Control Center.
    """

    APP_TITLE = "Aegis Quantum AI — MLOps Desktop Control Center"
    APP_VERSION = "v1.0.0-Offline"
    IEEE_STANDARD = "IEEE 2800 / IEEE Trans. Neural Networks"

    # Color Palette Tokens (Catppuccin Macchiato palette)
    COLORS = {
        "primary": "#89b4fa",       # Blue
        "secondary": "#cba6f7",     # Mauve
        "accent": "#f5e0dc",        # Flamingo
        "success": "#a6e3a1",       # Green
        "warning": "#f9e2af",       # Yellow
        "danger": "#f38ba8",        # Red
        "info": "#74c7ec",          # Sapphire
        "background": "#181825",    # Mantle
        "surface": "#1e1e2e",       # Base
        "card": "#313244",          # Surface0
        "text": "#cdd6f4",          # Text
        "subtext": "#a6adc8",       # Subtext0
        "border": "#45475a",        # Surface1
    }

    # Unicode Icon Symbols for Navigation Sidebar & Buttons
    ICONS = {
        "dashboard": "📊",
        "training": "⚡",
        "inference": "🔍",
        "experiments": "🧪",
        "benchmark": "⏱️",
        "evaluation": "📈",
        "datasets": "📁",
        "checkpoints": "💾",
        "models": "🧠",
        "hardware": "🖥️",
        "settings": "⚙️",
        "logs": "📜",
        "about": "ℹ️",
        "quantum": "⚛️",
        "start": "▶️",
        "pause": "⏸️",
        "resume": "⏯️",
        "stop": "⏹️",
        "restart": "🔄",
        "export": "📤",
        "import": "📥",
        "search": "🔍",
        "filter": "🗂️",
        "clear": "🗑️",
        "check": "✅",
        "warning": "⚠️",
        "error": "❌",
    }
