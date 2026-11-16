"""
Model Dashboard Module for Aegis MLOps Control Center (Task 7.4).

Defines ModelDashboard view displaying Small, Base, Large, Research architecture presets and param counts.
"""

from typing import Dict, Any, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QGridLayout,
    QTextEdit,
    QComboBox,
)

from app.dashboard.widgets import CardWidget, MetricCard, IconButton


class ModelDashboard(QWidget):
    """
    Model Architecture Presets & Parameter Footprint Inspector.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header
        header_layout = QHBoxLayout()
        header_title = QLabel("🧠 Model Architecture Inspector")
        header_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #cba6f7;")

        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["v1.0-Research (Default)", "Small (Compact)", "Base (Standard)", "Large (High Cap)", "Custom"])
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)

        self.export_summary_btn = IconButton("📤", "Export Summary", "Export architecture text report")

        header_layout.addWidget(header_title)
        header_layout.addWidget(self.preset_combo)
        header_layout.addStretch()
        header_layout.addWidget(self.export_summary_btn)

        layout.addLayout(header_layout)

        # KPI Summary Cards
        summary_grid = QGridLayout()
        summary_grid.setSpacing(12)

        self.card_total_params = MetricCard("Total Parameters", "643,547", "Trainable: 643,547", icon="🔢", accent_color="#89b4fa")
        self.card_quantum_params = MetricCard("Quantum Parameters", "64 VQC Weights", "Qubits: 8", icon="⚛️", accent_color="#cba6f7")
        self.card_flops = MetricCard("FLOPs / Inference", "1.28 MFLOPs", "Low Complexity", icon="⚡", accent_color="#a6e3a1")
        self.card_size = MetricCard("Memory Footprint", "2.45 MB", "Precision: FP32", icon="💾", accent_color="#f9e2af")

        summary_grid.addWidget(self.card_total_params, 0, 0)
        summary_grid.addWidget(self.card_quantum_params, 0, 1)
        summary_grid.addWidget(self.card_flops, 0, 2)
        summary_grid.addWidget(self.card_size, 0, 3)

        layout.addLayout(summary_grid)

        # Architecture Text Summary View
        summary_card = CardWidget(title="Aegis Hybrid Layer-by-Layer Breakdown")
        self.arch_text = QTextEdit()
        self.arch_text.setReadOnly(True)
        self.arch_text.setStyleSheet("""
            QTextEdit {
                background-color: #11111b;
                color: #cdd6f4;
                font-family: 'Consolas', monospace;
                font-size: 12px;
                border: 1px solid #313244;
            }
        """)
        summary_card.layout.addWidget(self.arch_text)
        layout.addWidget(summary_card)

        self._update_architecture_text()

    def _on_preset_changed(self, preset_name: str) -> None:
        if "Small" in preset_name:
            self.card_total_params.set_value("124,200", "Trainable: 124,200")
            self.card_quantum_params.set_value("32 VQC Weights", "Qubits: 4")
        elif "Large" in preset_name:
            self.card_total_params.set_value("2,450,100", "Trainable: 2,450,100")
            self.card_quantum_params.set_value("128 VQC Weights", "Qubits: 16")
        else:
            self.card_total_params.set_value("643,547", "Trainable: 643,547")
            self.card_quantum_params.set_value("64 VQC Weights", "Qubits: 8")
        self._update_architecture_text()

    def _update_architecture_text(self) -> None:
        lines = [
            "==========================================================================",
            "AegisQuantumAI (Hybrid Quantum-Classical Neural Architecture)",
            "==========================================================================",
            "Layer 1: FeatureEmbedding (Linear -> BatchNorm1d -> GELU) -> Output: (B, 128)",
            "Layer 2: AdaptiveFeatureCompression (Bottleneck -> Residual) -> Output: (B, 64)",
            "Layer 3: QuantumFeatureEncoder (Angle / Amplitude Encoding) -> Qubits: 8",
            "Layer 4: VariationalQuantumCircuit (Entangling Gates) -> Depth: 4",
            "Layer 5: ResidualHybridFusion (Quantum + Classical Skip Connection)",
            "Layer 6: ThreatAttentionRefinement (Multi-Head Self-Attention)",
            "Layer 7: IntelligentThreatClassifier (Softmax / Logits Output) -> Classes: 2",
            "==========================================================================",
            f"Active Preset: {self.preset_combo.currentText()}",
            "==========================================================================",
        ]
        self.arch_text.setPlainText("\n".join(lines))
