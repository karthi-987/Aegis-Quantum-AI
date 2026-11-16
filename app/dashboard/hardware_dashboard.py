"""
Hardware Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines HardwareDashboard view rendering live 1Hz telemetry graphs for CPU, RAM, GPU, VRAM, and System Info.
"""

from typing import Dict, Any, Optional, List
import platform
import sys
import torch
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


class HardwareDashboard(QWidget):
    """
    Live Hardware Telemetry & System Diagnostic Center.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header
        header_layout = QHBoxLayout()
        header_title = QLabel("🖥️ Hardware Telemetry & System Diagnostics")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        header_layout.addWidget(header_title)
        header_layout.addStretch()

        layout.addLayout(header_layout)

        # Metric KPI Cards
        cards_grid = QGridLayout()
        cards_grid.setSpacing(12)

        self.card_cpu = MetricCard("CPU Utilization", "0.0%", "Cores / Threads: --", icon="💻", accent_color="#89b4fa")
        self.card_ram = MetricCard("RAM Memory", "0.0 / 0.0 GB", "Usage: 0%", icon="🧠", accent_color="#a6e3a1")
        self.card_gpu = MetricCard("GPU Utilization", "0.0%", "CUDA: Available", icon="⚡", accent_color="#cba6f7")
        self.card_vram = MetricCard("GPU VRAM", "0 MB / 0 MB", "Usage: 0%", icon="💾", accent_color="#f9e2af")

        cards_grid.addWidget(self.card_cpu, 0, 0)
        cards_grid.addWidget(self.card_ram, 0, 1)
        cards_grid.addWidget(self.card_gpu, 0, 2)
        cards_grid.addWidget(self.card_vram, 0, 3)

        layout.addLayout(cards_grid)

        # Live Chart Section
        self.telemetry_chart = DashboardChartWidget(
            chart_type="line", title="Real-Time Hardware Resource Telemetry (1Hz)", xlabel="Time (s)", ylabel="Utilization %"
        )
        layout.addWidget(self.telemetry_chart)

        # System Diagnostics Bar
        sys_card = CardWidget(title="System Environment Info")
        sys_info_layout = QHBoxLayout()
        cuda_status = f"CUDA {torch.version.cuda}" if torch.cuda.is_available() else "CPU Mode"
        py_ver = f"Python {sys.version.split()[0]}"
        os_ver = f"OS: {platform.system()} {platform.release()}"
        torch_ver = f"PyTorch {torch.__version__}"

        sys_info_layout.addWidget(QLabel(f"<b>Environment:</b> {py_ver} | {torch_ver} | {cuda_status} | {os_ver}"))
        sys_card.layout.addLayout(sys_info_layout)
        layout.addWidget(sys_card)

        self.cpu_history: List[float] = []
        self.ram_history: List[float] = []
        self.gpu_history: List[float] = []

    def update_telemetry(self, data: Dict[str, Any]) -> None:
        """Updates UI metric cards and live line curves from RealtimeMonitor Worker signal."""
        cpu_pct = data.get("cpu_percent", 0.0)
        ram_pct = data.get("ram_percent", 0.0)
        ram_used = data.get("ram_used_gb", 0.0)
        ram_total = data.get("ram_total_gb", 0.0)
        gpu_pct = data.get("gpu_percent", 0.0)
        vram_used = data.get("vram_used_mb", 0.0)
        vram_total = data.get("vram_total_mb", 0.0)

        self.card_cpu.set_value(f"{cpu_pct:.1f}%")
        self.card_ram.set_value(f"{ram_used:.1f} / {ram_total:.1f} GB", f"Usage: {ram_pct:.1f}%")
        self.card_gpu.set_value(f"{gpu_pct:.1f}%")
        self.card_vram.set_value(f"{vram_used:.0f} / {vram_total:.0f} MB")

        self.cpu_history.append(cpu_pct)
        self.ram_history.append(ram_pct)
        self.gpu_history.append(gpu_pct)

        if len(self.cpu_history) > 60:
            self.cpu_history.pop(0)
            self.ram_history.pop(0)
            self.gpu_history.pop(0)

        self.telemetry_chart.plot_line_curves({
            "CPU %": self.cpu_history,
            "RAM %": self.ram_history,
            "GPU %": self.gpu_history,
        })
