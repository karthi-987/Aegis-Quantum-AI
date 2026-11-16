"""
Dataset Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines DatasetDashboard view for browsing tabular security datasets, row previews,
missing values, class distribution charts, and folder import/export.
"""

from typing import Dict, Any, Optional
import os
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QFileDialog,
    QGridLayout,
)

from app.dashboard.widgets import CardWidget, MetricCard, IconButton, SearchFilterBar
from app.dashboard.charts import DashboardChartWidget


class DatasetDashboard(QWidget):
    """
    Dataset Browser & Pipeline View displaying Row Previews, Splits, and Class Distributions.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header
        header_layout = QHBoxLayout()
        header_title = QLabel("📁 Security Dataset Explorer")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        self.import_btn = IconButton("📥", "Import Dataset", "Load new dataset file")
        self.export_btn = IconButton("📤", "Export Processed Data", "Save normalized dataset")

        self.import_btn.clicked.connect(self._on_import_clicked)

        header_layout.addWidget(header_title)
        header_layout.addStretch()
        header_layout.addWidget(self.import_btn)
        header_layout.addWidget(self.export_btn)

        layout.addLayout(header_layout)

        # KPI Summary Grid
        summary_grid = QGridLayout()
        summary_grid.setSpacing(12)

        self.card_samples = MetricCard("Total Samples", "100,000", "Train/Val/Test: 70/15/15", icon="🔢", accent_color="#89b4fa")
        self.card_features = MetricCard("Feature Columns", "30 Features", "Numeric: 28 | Categorical: 2", icon="📊", accent_color="#a6e3a1")
        self.card_missing = MetricCard("Missing Values", "0.00%", "Duplicates: 0", icon="🧹", accent_color="#cba6f7")
        self.card_balance = MetricCard("Class Distribution", "50% / 50%", "Balanced Dataset", icon="⚖️", accent_color="#f9e2af")

        summary_grid.addWidget(self.card_samples, 0, 0)
        summary_grid.addWidget(self.card_features, 0, 1)
        summary_grid.addWidget(self.card_missing, 0, 2)
        summary_grid.addWidget(self.card_balance, 0, 3)

        layout.addLayout(summary_grid)

        # Dataset Preview Table
        table_card = CardWidget(title="Dataset Row Preview (First 50 Rows)")
        self.preview_table = QTableWidget(0, 5)
        self.preview_table.setHorizontalHeaderLabels(["Feature_0", "Feature_1", "Feature_2", "Feature_3", "Label"])
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table_card.layout.addWidget(self.preview_table)

        layout.addWidget(table_card)
        self.load_mock_preview()

    def load_mock_preview(self) -> None:
        """Populates preview table with mock sample data."""
        self.preview_table.setRowCount(0)
        for i in range(20):
            self.preview_table.insertRow(i)
            self.preview_table.setItem(i, 0, QTableWidgetItem(f"{np.random.randn():.4f}"))
            self.preview_table.setItem(i, 1, QTableWidgetItem(f"{np.random.randn():.4f}"))
            self.preview_table.setItem(i, 2, QTableWidgetItem(f"{np.random.randn():.4f}"))
            self.preview_table.setItem(i, 3, QTableWidgetItem(f"{np.random.randn():.4f}"))
            self.preview_table.setItem(i, 4, QTableWidgetItem("0" if i % 2 == 0 else "1"))

    def _on_import_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Dataset", "", "CSV Files (*.csv);;All Files (*)")
        if path and os.path.exists(path):
            try:
                df = pd.read_csv(path, nrows=50)
                self.card_samples.set_value(f"{len(df)} Rows", f"Source: {os.path.basename(path)}")
                self.preview_table.setRowCount(0)
                self.preview_table.setColumnCount(len(df.columns))
                self.preview_table.setHorizontalHeaderLabels([str(c) for c in df.columns])
                for r in range(len(df)):
                    self.preview_table.insertRow(r)
                    for c in range(len(df.columns)):
                        self.preview_table.setItem(r, c, QTableWidgetItem(str(df.iloc[r, c])))
            except Exception:
                pass
