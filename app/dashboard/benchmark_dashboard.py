"""
Benchmark Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines BenchmarkDashboard view displaying latency, throughput, memory, quantum vs classical timing radar/bar charts.
"""

from typing import Dict, Any, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QGridLayout,
)

from app.dashboard.widgets import CardWidget, MetricCard, IconButton
from app.dashboard.charts import DashboardChartWidget


class BenchmarkDashboard(QWidget):
    """
    Performance Benchmarking View displaying Hardware & Quantum Execution Benchmarks.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header
        header_layout = QHBoxLayout()
        header_title = QLabel("⏱️ Performance Benchmark Center")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        self.run_btn = IconButton("▶️", "Run Benchmark", "Execute hardware benchmark suite")
        self.export_btn = IconButton("📤", "Export Report", "Export PDF/LaTeX report")

        header_layout.addWidget(header_title)
        header_layout.addStretch()
        header_layout.addWidget(self.run_btn)
        header_layout.addWidget(self.export_btn)

        layout.addLayout(header_layout)

        # Metric KPI Cards
        cards_grid = QGridLayout()
        cards_grid.setSpacing(12)

        self.card_latency = MetricCard("Inference Latency", "1.24 ms", "Target: < 5.0 ms", icon="⚡", accent_color="#89b4fa")
        self.card_throughput = MetricCard("Throughput", "806.4 samples/s", "Batch Size: 64", icon="🚀", accent_color="#a6e3a1")
        self.card_quantum_time = MetricCard("Quantum Time", "0.32 ms (25.8%)", "Qubits: 8", icon="⚛️", accent_color="#cba6f7")
        self.card_vram = MetricCard("Peak VRAM / Memory", "412 MB", "RAM: 1.2 GB", icon="💾", accent_color="#f9e2af")

        cards_grid.addWidget(self.card_latency, 0, 0)
        cards_grid.addWidget(self.card_throughput, 0, 1)
        cards_grid.addWidget(self.card_quantum_time, 0, 2)
        cards_grid.addWidget(self.card_vram, 0, 3)

        layout.addLayout(cards_grid)

        # Charts Section
        chart_layout = QHBoxLayout()
        self.bar_chart = DashboardChartWidget(
            chart_type="bar", title="Throughput Across Batch Sizes", xlabel="Samples / Second", ylabel="Batch Size"
        )
        self.radar_chart = DashboardChartWidget(
            chart_type="radar", title="Quantum vs Classical Resource Trade-off"
        )

        chart_layout.addWidget(self.bar_chart)
        chart_layout.addWidget(self.radar_chart)
        layout.addLayout(chart_layout)

        self.load_benchmark_data()

    def load_benchmark_data(self) -> None:
        """Populates benchmark charts with metrics."""
        self.bar_chart.plot_bar_chart(
            categories=["Batch 1", "Batch 8", "Batch 32", "Batch 64", "Batch 128"],
            values=[210.5, 450.2, 720.0, 806.4, 840.1],
            color="#a6e3a1",
        )
        self.radar_chart.plot_radar_chart(
            categories=["Accuracy", "Speed", "Low VRAM", "Quantum Depth", "Scalability"],
            values=[0.98, 0.85, 0.90, 0.80, 0.88],
            label="Hybrid Aegis Model",
        )
