"""
Training Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines TrainingDashboard view displaying training metrics, loss/accuracy charts, GPU/CPU % and controls.
"""

from typing import Dict, Any, Optional, List
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QProgressBar,
    QGridLayout,
)

from app.dashboard.widgets import CardWidget, MetricCard, IconButton, StatusBadge
from app.dashboard.charts import DashboardChartWidget
from app.dashboard.dashboard_utils import DashboardUtils


def render_training_dashboard(exp_data: Optional[Dict[str, Any]] = None) -> None:
    """Streamlit rendering function for Training telemetry dashboard tab."""
    import streamlit as st
    from app.dashboard.deployed_model_metadata import DEPLOYED_MODEL_METADATA

    meta = DEPLOYED_MODEL_METADATA
    st.subheader("⚡ Model Training Telemetry & Performance Curves")
    st.info(f"Displaying training partition statistics for `{meta['dataset']}`.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Training Split", f"{meta['train_samples']:,} samples")
    with col2:
        st.metric("Validation Split", f"{meta['val_samples']:,} samples")
    with col3:
        st.metric("Test Split", f"{meta['test_samples']:,} samples")

    if exp_data:
        st.json(exp_data)


class TrainingDashboard(QWidget):
    """
    Real-Time Training Dashboard View with Loss & Metric Charts and Execution Controls.
    """

    start_training_signal = Signal()
    pause_training_signal = Signal()
    resume_training_signal = Signal()
    stop_training_signal = Signal()
    restart_training_signal = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header & Controls Bar
        header_layout = QHBoxLayout()
        header_title = QLabel("⚡ Training Control & Progress")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        self.status_badge = StatusBadge("IDLE")

        self.start_btn = IconButton("▶️", "Start", "Start Hybrid Quantum Training")
        self.pause_btn = IconButton("⏸️", "Pause", "Pause Training Execution")
        self.resume_btn = IconButton("⏯️", "Resume", "Resume Training Execution")
        self.stop_btn = IconButton("⏹️", "Stop", "Halt Training Pipeline")
        self.restart_btn = IconButton("🔄", "Restart", "Restart Training from Epoch 0")

        self.pause_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)

        self.start_btn.clicked.connect(self.start_training_signal.emit)
        self.pause_btn.clicked.connect(self.pause_training_signal.emit)
        self.resume_btn.clicked.connect(self.resume_training_signal.emit)
        self.stop_btn.clicked.connect(self.stop_training_signal.emit)
        self.restart_btn.clicked.connect(self.restart_training_signal.emit)

        header_layout.addWidget(header_title)
        header_layout.addWidget(self.status_badge)
        header_layout.addStretch()
        header_layout.addWidget(self.start_btn)
        header_layout.addWidget(self.pause_btn)
        header_layout.addWidget(self.resume_btn)
        header_layout.addWidget(self.stop_btn)
        header_layout.addWidget(self.restart_btn)

        layout.addLayout(header_layout)

        # Metric Summary Cards Grid
        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(12)

        self.card_epoch = MetricCard("Epoch Progress", "0 / 100", "ETA: --", icon="🔄", accent_color="#89b4fa")
        self.card_loss = MetricCard("Training / Val Loss", "0.0000 / 0.0000", "Min Loss: --", icon="📉", accent_color="#f38ba8")
        self.card_acc = MetricCard("Accuracy / F1", "0.00% / 0.00", "Best: 0.00%", icon="🎯", accent_color="#a6e3a1")
        self.card_hardware = MetricCard("GPU / CPU / RAM", "0.0% / 0.0%", "VRAM: 0 MB", icon="💻", accent_color="#f9e2af")

        metrics_grid.addWidget(self.card_epoch, 0, 0)
        metrics_grid.addWidget(self.card_loss, 0, 1)
        metrics_grid.addWidget(self.card_acc, 0, 2)
        metrics_grid.addWidget(self.card_hardware, 0, 3)

        layout.addLayout(metrics_grid)

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # Live Chart Section
        chart_layout = QHBoxLayout()
        self.loss_chart = DashboardChartWidget(
            chart_type="line", title="Training & Validation Loss", xlabel="Epoch", ylabel="Loss Value"
        )
        self.accuracy_chart = DashboardChartWidget(
            chart_type="line", title="Model Accuracy & F1 Score", xlabel="Epoch", ylabel="Score"
        )

        chart_layout.addWidget(self.loss_chart)
        chart_layout.addWidget(self.accuracy_chart)
        layout.addLayout(chart_layout)

        # Internal History Tracking
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.accuracies: List[float] = []

    def update_training_metrics(self, data: Dict[str, Any]) -> None:
        """Updates UI metric cards, status, progress bar, and charts from training payload."""
        epoch = data.get("epoch", 0)
        max_epochs = data.get("max_epochs", 100)
        t_loss = data.get("train_loss", 0.0)
        v_loss = data.get("val_loss", 0.0)
        acc = data.get("accuracy", 0.0)
        f1 = data.get("f1_score", 0.0)
        status = data.get("status", "TRAINING")

        self.status_badge.set_status(status)
        pct = int((epoch / max_epochs) * 100) if max_epochs > 0 else 0
        self.progress_bar.setValue(pct)

        self.card_epoch.set_value(f"{epoch} / {max_epochs}", f"Progress: {pct}%")
        self.card_loss.set_value(f"{t_loss:.4f} / {v_loss:.4f}")
        self.card_acc.set_value(f"{acc*100:.2f}% / {f1:.4f}")

        if t_loss > 0:
            self.train_losses.append(t_loss)
            self.val_losses.append(v_loss)
            self.accuracies.append(acc)

            self.loss_chart.plot_line_curves({
                "Train Loss": self.train_losses,
                "Val Loss": self.val_losses,
            })
            self.accuracy_chart.plot_line_curves({
                "Accuracy": self.accuracies,
            })
