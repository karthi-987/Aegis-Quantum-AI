"""
PySide6 Desktop Dashboard Page for CIC-IDS2017 Comparative Evaluation.
Provides live interactive tables, metrics, and quantum telemetry inside the desktop MLOps window.
"""
from pathlib import Path
import json
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QHeaderView,
    QFrame,
    QScrollArea,
)


class CICComparisonDashboard(QWidget):
    """PySide6 Comparison Page for CIC-IDS2017."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.module_root = Path(__file__).resolve().parent.parent
        self.results_dir = self.module_root / "results"
        self._setup_ui()
        self.load_data()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # Header
        header = QLabel("🔬 CIC-IDS2017 Comparative Research & Quantum Evaluation")
        header.setStyleSheet("font-size: 20px; font-weight: bold; color: #89b4fa;")
        main_layout.addWidget(header)

        sub = QLabel("Rigorous empirical evaluation comparing Aegis Quantum AI with classical & graph baselines.")
        sub.setStyleSheet("font-size: 13px; color: #a6adc8;")
        main_layout.addWidget(sub)

        # Tabs
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        # Tab 1: Overall Model Comparison
        self.tab_overall = QWidget()
        self._setup_overall_tab()
        self.tabs.addTab(self.tab_overall, "📊 Overall Model Comparison")

        # Tab 2: Attack-Specific Comparison (Table XI)
        self.tab_attacks = QWidget()
        self._setup_attacks_tab()
        self.tabs.addTab(self.tab_attacks, "🎯 Attack-Specific (Table XI)")

        # Tab 3: Computational Efficiency
        self.tab_eff = QWidget()
        self._setup_eff_tab()
        self.tabs.addTab(self.tab_eff, "⚡ Computational Efficiency")

        # Tab 4: Quantum Ablation
        self.tab_ablation = QWidget()
        self._setup_ablation_tab()
        self.tabs.addTab(self.tab_ablation, "⚛️ Quantum Ablation Study")

    def _setup_overall_tab(self):
        layout = QVBoxLayout(self.tab_overall)
        self.overall_table = QTableWidget()
        layout.addWidget(self.overall_table)

    def _setup_attacks_tab(self):
        layout = QVBoxLayout(self.tab_attacks)
        self.attacks_table = QTableWidget()
        layout.addWidget(self.attacks_table)

    def _setup_eff_tab(self):
        layout = QVBoxLayout(self.tab_eff)
        self.eff_table = QTableWidget()
        layout.addWidget(self.eff_table)

    def _setup_ablation_tab(self):
        layout = QVBoxLayout(self.tab_ablation)
        self.ablation_table = QTableWidget()
        layout.addWidget(self.ablation_table)

    def _populate_table(self, table: QTableWidget, df: pd.DataFrame):
        if df.empty:
            table.setRowCount(1)
            table.setColumnCount(1)
            table.setItem(0, 0, QTableWidgetItem("No results yet. Run run_all.py first."))
            return

        table.setRowCount(len(df))
        table.setColumnCount(len(df.columns))
        table.setHorizontalHeaderLabels([str(c) for c in df.columns])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        for r_idx, row in df.iterrows():
            for c_idx, val in enumerate(row):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignCenter)
                table.setItem(r_idx, c_idx, item)

    def load_data(self):
        # Overall
        p_overall = self.results_dir / "overall_model_comparison.csv"
        if p_overall.exists():
            df = pd.read_csv(p_overall)
            self._populate_table(self.overall_table, df)

        # Attacks
        p_atk = self.results_dir / "attack_specific_comparison.csv"
        if p_atk.exists():
            df = pd.read_csv(p_atk)
            self._populate_table(self.attacks_table, df)

        # Efficiency
        p_eff = self.results_dir / "computational_efficiency.csv"
        if p_eff.exists():
            df = pd.read_csv(p_eff)
            self._populate_table(self.eff_table, df)

        # Ablation
        p_abl = self.results_dir / "ablation_study_results.csv"
        if p_abl.exists():
            df = pd.read_csv(p_abl)
            self._populate_table(self.ablation_table, df)
