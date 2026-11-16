"""
Settings Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines SettingsDashboard view for configuring themes, directories, device execution modes, and random seeds.
"""

from typing import Dict, Any, Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QSpinBox,
    QCheckBox,
    QFileDialog,
    QGridLayout,
)

from app.dashboard.widgets import CardWidget, IconButton
from app.dashboard.theme import ThemeManager


class SettingsDashboard(QWidget):
    """
    Application Settings View for Configuring Desktop Controls, Paths, and Hardware Devices.
    """

    theme_changed = Signal(str)

    def __init__(self, theme_manager: Optional[ThemeManager] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.theme_manager = theme_manager

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header
        header_layout = QHBoxLayout()
        header_title = QLabel("⚙️ Application Settings & Preferences")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        self.save_btn = IconButton("💾", "Save Settings", "Persist settings configuration")
        header_layout.addWidget(header_title)
        header_layout.addStretch()
        header_layout.addWidget(self.save_btn)
        layout.addLayout(header_layout)

        # Settings Form Layout
        form_card = CardWidget(title="General & Execution Preferences")
        form_grid = QGridLayout()
        form_grid.setSpacing(12)

        # Theme Selection
        form_grid.addWidget(QLabel("UI Theme:"), 0, 0)
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["Dark", "Light", "High Contrast"])
        self.theme_combo.currentTextChanged.connect(self._on_theme_changed)
        form_grid.addWidget(self.theme_combo, 0, 1)

        # Execution Device
        form_grid.addWidget(QLabel("Execution Device:"), 1, 0)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CUDA (NVIDIA GPU)", "CPU (Multi-threaded)", "Mixed Precision (FP16)"])
        form_grid.addWidget(self.device_combo, 1, 1)

        # Dataset Root Path
        form_grid.addWidget(QLabel("Dataset Directory:"), 2, 0)
        self.dataset_path_input = QLineEdit("data/processed")
        form_grid.addWidget(self.dataset_path_input, 2, 1)

        # Checkpoint Root Path
        form_grid.addWidget(QLabel("Checkpoint Directory:"), 3, 0)
        self.chk_path_input = QLineEdit("checkpoints")
        form_grid.addWidget(self.chk_path_input, 3, 1)

        # Output Root Path
        form_grid.addWidget(QLabel("Results & Reports Directory:"), 4, 0)
        self.out_path_input = QLineEdit("results")
        form_grid.addWidget(self.out_path_input, 4, 1)

        # Random Seed
        form_grid.addWidget(QLabel("Global Random Seed:"), 5, 0)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        form_grid.addWidget(self.seed_spin, 5, 1)

        # Autosave Checkbox
        self.autosave_check = QCheckBox("Enable Automatic Checkpointing & Log Autosave")
        self.autosave_check.setChecked(True)
        form_grid.addWidget(self.autosave_check, 6, 0, 1, 2)

        form_card.layout.addLayout(form_grid)
        layout.addWidget(form_card)

    def _on_theme_changed(self, theme_name: str) -> None:
        """Triggers theme_changed signal when user selects new theme from dropdown."""
        t_key = theme_name.lower().replace(" ", "_")
        if self.theme_manager:
            self.theme_manager.set_theme(t_key)
        self.theme_changed.emit(t_key)
