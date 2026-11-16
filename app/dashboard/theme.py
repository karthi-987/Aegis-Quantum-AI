"""
Theme Management Module for Aegis Quantum AI MLOps Dashboard (Task 7.4).

Defines DarkTheme, LightTheme, and HighContrastTheme stylesheets and ThemeManager.
"""

from typing import Dict, Any, List, Optional, Callable

COLOR_PALETTE: Dict[str, str] = {
    "background": "#0e1117",
    "card_bg": "#1e1e2e",
    "text": "#cdd6f4",
    "subtext": "#a6adc8",
    "accent": "#89b4fa",
    "primary": "#89b4fa",
    "success": "#a6e3a1",
    "warning": "#f9e2af",
    "danger": "#f38ba8",
    "purple": "#cba6f7",
    "teal": "#94e2d5",
}


def get_custom_css(theme_mode: str = "dark") -> str:
    """Returns Streamlit CSS styling block for theme injection."""
    is_dark = theme_mode.lower() == "dark"
    bg_color = "#0e1117" if is_dark else "#ffffff"
    text_color = "#cdd6f4" if is_dark else "#1f2937"
    card_bg = "#1e1e2e" if is_dark else "#f3f4f6"
    accent = "#89b4fa" if is_dark else "#2563eb"

    return f"""
    <style>
        .stApp {{
            background-color: {bg_color};
            color: {text_color};
        }}
        .metric-card {{
            background-color: {card_bg};
            border-radius: 8px;
            padding: 16px;
            border: 1px solid #313244;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }}
        .metric-title {{
            font-size: 0.875rem;
            color: #a6adc8;
            font-weight: 500;
        }}
        .metric-value {{
            font-size: 1.5rem;
            color: {accent};
            font-weight: 700;
        }}
    </style>
    """


class ThemeManager:
    """
    Manages active application theme and provides QSS stylesheets for PySide6 widgets.
    """

    DARK_QSS = """
    QMainWindow, QDialog, QWidget {
        background-color: #181825;
        color: #cdd6f4;
        font-family: 'Segoe UI', -apple-system, sans-serif;
        font-size: 13px;
    }
    QToolBar {
        background-color: #1e1e2e;
        border-bottom: 1px solid #313244;
        padding: 4px;
        spacing: 6px;
    }
    QStatusBar {
        background-color: #11111b;
        color: #a6adc8;
        border-top: 1px solid #313244;
    }
    QDockWidget {
        titlebar-close-icon: url(close.png);
        titlebar-normal-icon: url(undock.png);
        border: 1px solid #313244;
    }
    QDockWidget::title {
        background: #1e1e2e;
        padding-left: 8px;
        padding-top: 4px;
        color: #cba6f7;
        font-weight: bold;
    }
    QTabWidget::pane {
        border: 1px solid #313244;
        background-color: #1e1e2e;
    }
    QTabBar::tab {
        background: #181825;
        color: #a6adc8;
        padding: 8px 16px;
        border-top-left-radius: 4px;
        border-top-right-radius: 4px;
        margin-right: 2px;
    }
    QTabBar::tab:selected {
        background: #1e1e2e;
        color: #89b4fa;
        border-bottom: 2px solid #89b4fa;
        font-weight: bold;
    }
    QPushButton {
        background-color: #313244;
        color: #cdd6f4;
        border: 1px solid #45475a;
        border-radius: 4px;
        padding: 6px 14px;
        font-weight: 500;
    }
    QPushButton:hover {
        background-color: #45475a;
        border-color: #89b4fa;
    }
    QPushButton:pressed {
        background-color: #89b4fa;
        color: #11111b;
    }
    QPushButton:disabled {
        background-color: #181825;
        color: #585b70;
        border-color: #313244;
    }
    QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
        background-color: #11111b;
        color: #cdd6f4;
        border: 1px solid #45475a;
        border-radius: 4px;
        padding: 6px;
    }
    QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
        border: 1px solid #89b4fa;
    }
    QTableWidget, QTableView, QTreeWidget, QListView {
        background-color: #1e1e2e;
        color: #cdd6f4;
        gridline-color: #313244;
        border: 1px solid #313244;
        selection-background-color: #45475a;
        selection-color: #89b4fa;
    }
    QHeaderView::section {
        background-color: #181825;
        color: #cba6f7;
        padding: 6px;
        font-weight: bold;
        border: 1px solid #313244;
    }
    QProgressBar {
        border: 1px solid #313244;
        border-radius: 4px;
        text-align: center;
        background-color: #11111b;
        color: #cdd6f4;
    }
    QProgressBar::chunk {
        background-color: #a6e3a1;
        width: 10px;
    }
    QScrollBar:vertical {
        background: #181825;
        width: 10px;
        margin: 0px;
    }
    QScrollBar::handle:vertical {
        background: #45475a;
        min-height: 20px;
        border-radius: 5px;
    }
    QGroupBox {
        border: 1px solid #313244;
        border-radius: 6px;
        margin-top: 12px;
        padding-top: 12px;
        font-weight: bold;
        color: #cba6f7;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 0 6px;
    }
    """

    LIGHT_QSS = """
    QMainWindow, QDialog, QWidget {
        background-color: #e6e9ef;
        color: #4c4f69;
        font-family: 'Segoe UI', -apple-system, sans-serif;
        font-size: 13px;
    }
    QToolBar {
        background-color: #eff1f5;
        border-bottom: 1px solid #ccd0da;
        padding: 4px;
    }
    QStatusBar {
        background-color: #dce0e8;
        color: #5c5f77;
        border-top: 1px solid #ccd0da;
    }
    QPushButton {
        background-color: #ccd0da;
        color: #4c4f69;
        border: 1px solid #bcc0cc;
        border-radius: 4px;
        padding: 6px 14px;
    }
    QPushButton:hover {
        background-color: #bcc0cc;
    }
    QLineEdit, QTextEdit, QComboBox {
        background-color: #ffffff;
        color: #4c4f69;
        border: 1px solid #bcc0cc;
        border-radius: 4px;
        padding: 6px;
    }
    QTableWidget, QTableView {
        background-color: #ffffff;
        color: #4c4f69;
        gridline-color: #e6e9ef;
        selection-background-color: #1e66f5;
        selection-color: #ffffff;
    }
    QHeaderView::section {
        background-color: #eff1f5;
        color: #8839ef;
        padding: 6px;
        font-weight: bold;
        border: 1px solid #ccd0da;
    }
    """

    HIGH_CONTRAST_QSS = """
    QMainWindow, QWidget {
        background-color: #000000;
        color: #ffffff;
        font-family: monospace;
        font-size: 14px;
    }
    QPushButton {
        background-color: #000000;
        color: #ffff00;
        border: 2px solid #ffff00;
        border-radius: 0px;
        padding: 6px 14px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: #ffff00;
        color: #000000;
    }
    QLineEdit, QTextEdit, QTableWidget {
        background-color: #000000;
        color: #00ff00;
        border: 2px solid #00ff00;
    }
    QHeaderView::section {
        background-color: #000000;
        color: #00ffff;
        border: 2px solid #00ffff;
        font-weight: bold;
    }
    """

    def __init__(self, default_theme: str = "dark"):
        self.active_theme = default_theme.lower()
        self._listeners: List[Callable[[str], None]] = []

    def get_stylesheet(self, theme_name: Optional[str] = None) -> str:
        """Returns QSS stylesheet string for specified or active theme."""
        theme = (theme_name or self.active_theme).lower()
        if theme == "light":
            return self.LIGHT_QSS
        elif theme in ("high_contrast", "highcontrast"):
            return self.HIGH_CONTRAST_QSS
        return self.DARK_QSS

    def set_theme(self, theme_name: str) -> str:
        """Sets active theme and notifies all registered listeners."""
        self.active_theme = theme_name.lower()
        qss = self.get_stylesheet()
        for listener in self._listeners:
            try:
                listener(self.active_theme)
            except Exception:
                pass
        return qss

    def register_listener(self, callback: Callable[[str], None]) -> None:
        """Registers listener callback triggered when active theme changes."""
        if callback not in self._listeners:
            self._listeners.append(callback)
