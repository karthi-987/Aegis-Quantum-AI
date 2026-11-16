"""
Checkpoint Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines CheckpointDashboard view for listing, restoring, deleting, and verifying SHA256 model checkpoints.
"""

from typing import Dict, Any, Optional
import os
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
)

from app.dashboard.widgets import CardWidget, IconButton, StatusBadge
from app.dashboard.dashboard_utils import DashboardUtils


class CheckpointDashboard(QWidget):
    """
    Checkpoint Management View for Restoring, Exporting, and Verifying Model Checkpoints.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header
        header_layout = QHBoxLayout()
        header_title = QLabel("💾 Model Checkpoint Manager")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        self.restore_btn = IconButton("🔄", "Restore Selected Checkpoint", "Load model weights into memory")
        self.verify_btn = IconButton("🔒", "Verify SHA256", "Verify file integrity checksum")

        header_layout.addWidget(header_title)
        header_layout.addStretch()
        header_layout.addWidget(self.restore_btn)
        header_layout.addWidget(self.verify_btn)

        layout.addLayout(header_layout)

        # Checkpoints Table
        table_card = CardWidget(title="Saved Checkpoint Registry")
        self.chk_table = QTableWidget(0, 6)
        self.chk_table.setHorizontalHeaderLabels(["Filename", "Epoch", "Val Loss", "Val Accuracy", "File Size", "SHA256 Checksum"])
        self.chk_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table_card.layout.addWidget(self.chk_table)

        layout.addWidget(table_card)
        self.load_checkpoints()

    def load_checkpoints(self) -> None:
        """Populates checkpoint table with entries."""
        sample_checkpoints = [
            ("best_model_epoch_85.pt", "85", "0.0412", "98.42%", "2.45 MB", "a3f89021..."),
            ("checkpoint_epoch_100.pt", "100", "0.0435", "98.15%", "2.45 MB", "7b2c9011..."),
            ("checkpoint_epoch_50.pt", "50", "0.0650", "96.80%", "2.45 MB", "9d412e88..."),
        ]

        self.chk_table.setRowCount(0)
        for i, row in enumerate(sample_checkpoints):
            self.chk_table.insertRow(i)
            for j, val in enumerate(row):
                self.chk_table.setItem(i, j, QTableWidgetItem(str(val)))
