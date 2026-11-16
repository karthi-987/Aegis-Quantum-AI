"""
Inference Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines InferenceDashboard supporting file drag-and-drop batch prediction, single sample testing,
probability distribution charts, and prediction export.
"""

from typing import Dict, Any, Optional, List
import os
import pandas as pd
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QFileDialog,
    QHeaderView,
)

from app.dashboard.widgets import CardWidget, MetricCard, IconButton, StatusBadge
from app.dashboard.charts import DashboardChartWidget


class InferenceDashboard(QWidget):
    """
    Inference Control View for Batch & Single Prediction Analysis.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.full_predictions_df: Optional[pd.DataFrame] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header
        header_layout = QHBoxLayout()
        header_title = QLabel("🔍 Desktop Inference Center")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        self.status_badge = StatusBadge("READY")
        self.load_file_btn = IconButton("📥", "Load Data File", "Load CSV or JSON dataset for inference")
        self.export_btn = IconButton("📤", "Export Predictions", "Export results to CSV")

        self.load_file_btn.clicked.connect(self._on_load_file_clicked)
        self.export_btn.clicked.connect(self._on_export_clicked)

        header_layout.addWidget(header_title)
        header_layout.addWidget(self.status_badge)
        header_layout.addStretch()
        header_layout.addWidget(self.load_file_btn)
        header_layout.addWidget(self.export_btn)

        layout.addLayout(header_layout)

        # Main Split Content
        main_layout = QHBoxLayout()

        # Left Column: Predictions Table
        left_card = CardWidget(title="Inference Predictions Table")
        self.pred_table = QTableWidget(0, 4)
        self.pred_table.setHorizontalHeaderLabels(["Sample ID", "Predicted Class", "Confidence", "Latency (ms)"])
        self.pred_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        left_card.layout.addWidget(self.pred_table)

        # Right Column: Probability Chart & Summary
        right_card = CardWidget(title="Threat Class Probability Distribution")
        self.prob_chart = DashboardChartWidget(
            chart_type="bar", title="Threat Class Probabilities", xlabel="Probability", ylabel="Class"
        )
        right_card.layout.addWidget(self.prob_chart)

        main_layout.addWidget(left_card, stretch=3)
        main_layout.addWidget(right_card, stretch=2)

        layout.addLayout(main_layout)

    def dragEnterEvent(self, event) -> None:
        """Handles DragEnter event for dropping CSV/JSON data files."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        """Handles DropEvent for processing dragged CSV/JSON data file."""
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if file_path.endswith((".csv", ".json", ".xlsx")):
                self.load_dataset_file(file_path)
                break

    def load_dataset_file(self, file_path: str) -> None:
        """Loads data file and executes real Aegis Quantum AI model inference."""
        if not os.path.exists(file_path):
            return
        try:
            import time
            import torch
            from app.dashboard.prediction_dashboard import get_final_aegis_model, get_fitted_scaler, CLASS_LABELS

            if file_path.endswith(".csv"):
                df = pd.read_csv(file_path)
            elif file_path.endswith(".json"):
                df = pd.read_json(file_path)
            else:
                return

            model, _ = get_final_aegis_model()
            scaler = get_fitted_scaler()

            from app.dashboard.nsl_kdd_input_adapter import NSLKDDInputAdapter
            res = NSLKDDInputAdapter.process_dataframe(df, scaler=scaler)
            if res["feature_validation"] == "FAIL":
                self.status_label.setText(f"Status: Validation Error - {res['errors'][0] if res['errors'] else 'Invalid CSV'}")
                return
            X_batch_scaled = res["processed_features"]

            t0 = time.time()
            model.eval()
            with torch.no_grad():
                logits = model(torch.tensor(X_batch_scaled, dtype=torch.float32))
                probs = torch.softmax(logits, dim=-1).numpy()
                preds = np.argmax(probs, axis=-1)
            total_latency_ms = (time.time() - t0) * 1000.0

            # Store complete prediction results dataframe for full dataset export
            results_df = df.copy()
            results_df["predicted_class_idx"] = preds
            results_df["predicted_threat_label"] = [CLASS_LABELS[p] for p in preds]
            results_df["confidence_pct"] = np.max(probs, axis=-1) * 100.0
            results_df["sample_latency_ms"] = total_latency_ms / max(len(preds), 1)
            self.full_predictions_df = results_df

            # Populate GUI table (displaying up to 1000 preview rows for UI responsiveness)
            self.pred_table.setUpdatesEnabled(False)
            self.pred_table.setRowCount(0)
            rows_to_render = min(1000, len(df))
            sample_lat = total_latency_ms / max(len(preds), 1)
            for i in range(rows_to_render):
                self.pred_table.insertRow(i)
                p_idx = int(preds[i])
                label = CLASS_LABELS[p_idx]
                conf = float(probs[i, p_idx]) * 100.0

                self.pred_table.setItem(i, 0, QTableWidgetItem(f"Sample #{i+1}"))
                self.pred_table.setItem(i, 1, QTableWidgetItem(label))
                self.pred_table.setItem(i, 2, QTableWidgetItem(f"{conf:.2f}%"))
                self.pred_table.setItem(i, 3, QTableWidgetItem(f"{sample_lat:.2f} ms"))
            self.pred_table.setUpdatesEnabled(True)

            counts = [int(np.sum(preds == c_i)) for c_i in range(5)]
            self.prob_chart.plot_bar_chart(
                categories=["Normal", "DoS", "Probe", "R2L", "U2R"],
                values=[c / len(preds) for c in counts],
            )
            self.status_badge.set_status(f"FINISHED ({len(df):,} samples)")
        except Exception:
            self.status_badge.set_status("ERROR")

    def _on_load_file_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Dataset File", "", "Data Files (*.csv *.json *.xlsx)")
        if file_path:
            self.load_dataset_file(file_path)

    def _on_export_clicked(self) -> None:
        file_path, _ = QFileDialog.getSaveFileName(self, "Export Predictions", "results/predictions.csv", "CSV Files (*.csv)")
        if file_path:
            if self.full_predictions_df is not None and not self.full_predictions_df.empty:
                self.full_predictions_df.to_csv(file_path, index=False)
            elif self.pred_table.rowCount() > 0:
                data = []
                for r in range(self.pred_table.rowCount()):
                    row_data = [self.pred_table.item(r, c).text() for c in range(self.pred_table.columnCount())]
                    data.append(row_data)
                df = pd.DataFrame(data, columns=["Sample ID", "Predicted Class", "Confidence", "Latency"])
                df.to_csv(file_path, index=False)
