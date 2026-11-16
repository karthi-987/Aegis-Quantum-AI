"""
Custom PySide6 Widget Library for Aegis MLOps Control Center (Task 7.4).

Defines CardWidget, MetricCard, IconButton, StatusBadge, SearchFilterBar, and TableHeader.
"""

from typing import Dict, Any, Optional, Callable, List
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QTableWidget,
    QHeaderView,
    QSizePolicy,
)

from app.dashboard.resources import DashboardResources


class CardWidget(QFrame):
    """Container Frame with rounded borders and padding for dashboard layout sections."""

    def __init__(self, title: Optional[str] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setFrameShadow(QFrame.Raised)
        self.setObjectName("CardWidget")
        self.setStyleSheet("""
            #CardWidget {
                background-color: #1e1e2e;
                border: 1px solid #313244;
                border-radius: 8px;
            }
        """)

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(16, 16, 16, 16)
        self.layout.setSpacing(12)

        if title:
            self.title_label = QLabel(title)
            self.title_label.setStyleSheet("font-size: 15px; font-weight: bold; color: #cba6f7;")
            self.layout.addWidget(self.title_label)


class MetricCard(CardWidget):
    """Summary KPI Card Widget displaying Title, Primary Metric Value, Subtitle, and Icon."""

    def __init__(
        self,
        title: str,
        value: str = "--",
        subtitle: str = "",
        icon: str = "📊",
        accent_color: str = "#89b4fa",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(title=None, parent=parent)
        self.accent_color = accent_color

        header_layout = QHBoxLayout()
        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet("font-size: 12px; color: #a6adc8; font-weight: 500;")

        self.icon_lbl = QLabel(icon)
        self.icon_lbl.setStyleSheet("font-size: 18px;")

        header_layout.addWidget(self.title_lbl)
        header_layout.addStretch()
        header_layout.addWidget(self.icon_lbl)

        self.value_lbl = QLabel(value)
        self.value_lbl.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {accent_color};")

        self.subtitle_lbl = QLabel(subtitle)
        self.subtitle_lbl.setStyleSheet("font-size: 11px; color: #a6adc8;")

        self.layout.addLayout(header_layout)
        self.layout.addWidget(self.value_lbl)
        self.layout.addWidget(self.subtitle_lbl)

    def set_value(self, value: str, subtitle: Optional[str] = None) -> None:
        """Updates primary metric value text."""
        self.value_lbl.setText(value)
        if subtitle is not None:
            self.subtitle_lbl.setText(subtitle)


class StatusBadge(QLabel):
    """Badge Widget representing system status state (IDLE, TRAINING, ONLINE, ERROR)."""

    def __init__(self, status: str = "IDLE", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.set_status(status)

    def set_status(self, status: str) -> None:
        """Updates badge text and color styling."""
        st = status.upper()
        self.setText(f" {st} ")
        if st in ("ONLINE", "READY", "PASSED", "FINISHED"):
            color = "#a6e3a1"
            bg = "#1e3a29"
        elif st in ("TRAINING", "RUNNING", "COMPUTING", "BUSY"):
            color = "#89b4fa"
            bg = "#1e2a4a"
        elif st in ("WARNING", "PAUSED"):
            color = "#f9e2af"
            bg = "#3a341e"
        elif st in ("ERROR", "FAILED", "CRITICAL"):
            color = "#f38ba8"
            bg = "#3a1e26"
        else:
            color = "#a6adc8"
            bg = "#313244"

        self.setStyleSheet(f"""
            QLabel {{
                background-color: {bg};
                color: {color};
                border: 1px solid {color};
                border-radius: 4px;
                font-size: 11px;
                font-weight: bold;
                padding: 2px 8px;
            }}
        """)


class IconButton(QPushButton):
    """QPushButton with Icon Glyph and hover tooltip."""

    def __init__(self, icon: str, text: str = "", tooltip: str = "", parent: Optional[QWidget] = None):
        label = f"{icon} {text}".strip()
        super().__init__(label, parent)
        if tooltip:
            self.setToolTip(tooltip)


class SearchFilterBar(QWidget):
    """Search input field + Filter dropdown + Clear button toolbar layout."""

    search_changed = Signal(str)
    filter_changed = Signal(str)

    def __init__(
        self,
        placeholder: str = "Search...",
        filter_options: Optional[List[str]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(placeholder)
        self.search_input.textChanged.connect(self.search_changed.emit)

        self.filter_combo = QComboBox()
        if filter_options:
            self.filter_combo.addItems(filter_options)
        self.filter_combo.currentTextChanged.connect(self.filter_changed.emit)

        self.clear_btn = IconButton("🗑️", "Clear", "Clear search filters")
        self.clear_btn.clicked.connect(self.clear_filters)

        layout.addWidget(self.search_input, stretch=2)
        if filter_options:
            layout.addWidget(self.filter_combo, stretch=1)
        layout.addWidget(self.clear_btn)

    def clear_filters(self) -> None:
        """Resets search input and filter dropdown."""
        self.search_input.clear()
        if self.filter_combo.count() > 0:
            self.filter_combo.setCurrentIndex(0)


class TableHeader(QHeaderView):
    """Formatted QTableWidget HeaderView with styled column labels."""

    def __init__(self, orientation=Qt.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.setSectionResizeMode(QHeaderView.Stretch)
        self.setStyleSheet("""
            QHeaderView::section {
                background-color: #181825;
                color: #cba6f7;
                padding: 8px;
                font-weight: bold;
                border-bottom: 2px solid #89b4fa;
            }
        """)
