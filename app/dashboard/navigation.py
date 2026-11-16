"""
Navigation Sidebar Module for Aegis MLOps Control Center (Task 7.4).

Defines NavigationSidebar supporting dynamic page switching signals and active item highlights.
"""

from typing import Dict, Any, Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFrame,
    QButtonGroup,
)

from app.dashboard.resources import DashboardResources


class NavigationSidebar(QFrame):
    """
    Collapsible Left Navigation Sidebar for MLOps Desktop Control Center.
    """

    page_changed = Signal(str)

    NAV_ITEMS = [
        ("dashboard", "Dashboard", "📊"),
        ("training", "Training", "⚡"),
        ("inference", "Inference", "🔍"),
        ("experiments", "Experiments", "🧪"),
        ("benchmark", "Benchmark", "⏱️"),
        ("evaluation", "Evaluation", "📈"),
        ("datasets", "Datasets", "📁"),
        ("checkpoints", "Checkpoints", "💾"),
        ("models", "Models", "🧠"),
        ("hardware", "Hardware", "🖥️"),
        ("settings", "Settings", "⚙️"),
        ("logs", "Log Console", "📜"),
    ]

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("NavigationSidebar")
        self.setStyleSheet("""
            #NavigationSidebar {
                background-color: #181825;
                border-right: 1px solid #313244;
            }
            QPushButton {
                background-color: transparent;
                color: #a6adc8;
                border: none;
                border-radius: 6px;
                text-align: left;
                padding: 10px 14px;
                font-size: 13px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #313244;
                color: #cdd6f4;
            }
            QPushButton:checked {
                background-color: #45475a;
                color: #89b4fa;
                font-weight: bold;
                border-left: 4px solid #89b4fa;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 16)
        layout.setSpacing(4)

        # Header Title
        title_layout = QHBoxLayout()
        logo_lbl = QLabel("⚛️ Aegis Quantum AI")
        logo_lbl.setStyleSheet("font-size: 15px; font-weight: bold; color: #cba6f7;")
        title_layout.addWidget(logo_lbl)
        layout.addLayout(title_layout)

        sub_lbl = QLabel("Offline MLOps Control Center")
        sub_lbl.setStyleSheet("font-size: 10px; color: #a6adc8; margin-bottom: 12px;")
        layout.addWidget(sub_lbl)

        # Navigation Button Group
        self.button_group = QButtonGroup(self)
        self.button_group.setExclusive(True)
        self._buttons: Dict[str, QPushButton] = {}

        for page_key, label, icon in self.NAV_ITEMS:
            btn = QPushButton(f"{icon}  {label}")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            self.button_group.addButton(btn)
            self._buttons[page_key] = btn
            btn.clicked.connect(lambda checked=False, k=page_key: self._on_button_clicked(k))
            layout.addWidget(btn)

        layout.addStretch()

        # Footer Status
        footer = QLabel("IEEE Quantum AI v1.0")
        footer.setStyleSheet("font-size: 10px; color: #585b70; text-align: center;")
        layout.addWidget(footer)

        # Set default active page
        if "dashboard" in self._buttons:
            self._buttons["dashboard"].setChecked(True)

    def _on_button_clicked(self, page_key: str) -> None:
        """Triggers page_changed signal."""
        self.page_changed.emit(page_key)

    def set_active_page(self, page_key: str) -> None:
        """Programmatically checks specified navigation button."""
        if page_key in self._buttons:
            self._buttons[page_key].setChecked(True)
            self.page_changed.emit(page_key)

    def add_nav_item(self, page_key: str, label: str, icon: str) -> QPushButton:
        """Add-only extension: dynamically appends a navigation item."""
        btn = QPushButton(f"{icon}  {label}")
        btn.setCheckable(True)
        btn.setCursor(Qt.PointingHandCursor)
        self.button_group.addButton(btn)
        self._buttons[page_key] = btn
        btn.clicked.connect(lambda checked=False, k=page_key: self._on_button_clicked(k))
        # Insert before stretch & footer
        self.layout().insertWidget(self.layout().count() - 2, btn)
        return btn
