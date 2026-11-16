"""
Experiment Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines ExperimentDashboard for inspecting, comparing, filtering, and archiving training experiments.
"""

from typing import Dict, Any, Optional, List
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

from app.dashboard.widgets import CardWidget, SearchFilterBar, IconButton, StatusBadge
from app.dashboard.charts import DashboardChartWidget
from app.experiment.experiment_manager import AegisExperimentManager


class ExperimentDashboard(QWidget):
    """
    Experiment Control View for Tracking, Comparing, and Managing ML Experiments.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header
        header_layout = QHBoxLayout()
        header_title = QLabel("🧪 Experiment Tracking & Comparison")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        self.compare_btn = IconButton("📊", "Compare Experiments", "Compare selected experiments")
        self.archive_btn = IconButton("📦", "Archive", "Archive experiment")

        header_layout.addWidget(header_title)
        header_layout.addStretch()
        header_layout.addWidget(self.compare_btn)
        header_layout.addWidget(self.archive_btn)

        layout.addLayout(header_layout)

        # Filter Bar
        self.search_filter = SearchFilterBar(
            placeholder="Search experiments...",
            filter_options=["All Statuses", "COMPLETED", "RUNNING", "FAILED", "ARCHIVED"],
        )
        layout.addWidget(self.search_filter)

        # Table & Comparison split
        split_layout = QHBoxLayout()

        # Left: Experiments Table
        table_card = CardWidget(title="Experiment Runs")
        self.exp_table = QTableWidget(0, 6)
        self.exp_table.setHorizontalHeaderLabels(["ID", "Name", "Accuracy", "F1 Score", "Status", "Timestamp"])
        self.exp_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table_card.layout.addWidget(self.exp_table)

        # Right: Comparison Chart
        chart_card = CardWidget(title="Experiment Metrics Comparison")
        self.chart = DashboardChartWidget(
            chart_type="bar", title="Best Validation Accuracy Comparison", xlabel="Accuracy %", ylabel="Experiment"
        )
        chart_card.layout.addWidget(self.chart)

        split_layout.addWidget(table_card, stretch=3)
        split_layout.addWidget(chart_card, stretch=2)

        layout.addLayout(split_layout)

        self.load_experiments()

    def load_experiments(self) -> None:
        """Populates experiment table with mock or recorded experiment runs."""
        sample_experiments = [
            ("EXP-001", "Hybrid_Quantum_ResNet", "98.42%", "0.9830", "COMPLETED", "2026-08-05 10:15"),
            ("EXP-002", "Baseline_Transformer", "96.15%", "0.9590", "COMPLETED", "2026-08-05 11:30"),
            ("EXP-003", "Adaptive_Compress_Q8", "97.80%", "0.9775", "COMPLETED", "2026-08-05 12:45"),
            ("EXP-004", "Quantum_VQC_Trial", "94.20%", "0.9410", "RUNNING", "2026-08-05 14:00"),
        ]

        self.exp_table.setRowCount(0)
        for i, row in enumerate(sample_experiments):
            self.exp_table.insertRow(i)
            for j, val in enumerate(row):
                self.exp_table.setItem(i, j, QTableWidgetItem(str(val)))

        self.chart.plot_bar_chart(
            categories=["Hybrid_Quantum_ResNet", "Adaptive_Compress_Q8", "Baseline_Transformer", "Quantum_VQC_Trial"],
            values=[98.42, 97.80, 96.15, 94.20],
            color="#89b4fa",
        )
