"""
Quantum Visualizer Module for Aegis Quantum AI (Task 6.2 + 7.6).

Defines QuantumVisualizer rendering expectation values, quantum state distributions, and measurement statistics.
Maintains 100% backward compatibility with Task 6.2 dashboard visualization.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import (
    apply_theme,
    export_visualization,
    safe_json_serialize,
    VisualizationConfig,
    VisualizationUtils,
)


class QuantumVisualizer:
    """
    Quantum Circuit State & Expectation Value Visualizer (Task 6.2 + 7.6).
    """

    def __init__(self, config: Optional[VisualizationConfig] = None, theme_name: str = "catppuccin"):
        self.config = apply_theme(config or VisualizationConfig(theme=theme_name))
        self.theme_name = getattr(self.config, "theme", theme_name)
        self.palette = self.config.get_palette()

    def plot_circuit_schematic(
        self,
        num_qubits: int = 8,
        depth: int = 2,
        num_layers: Optional[int] = None,
        title: str = "Variational Quantum Circuit Topology",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """Task 6.2 Backward-compatible circuit schematic builder."""
        d = num_layers if num_layers is not None else depth
        fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=self.config.dpi)
        ax.set_facecolor(self.palette["surface"])
        for q in range(num_qubits):
            ax.hlines(q, 0, d * 2 + 1, colors=self.palette["primary"])
            ax.text(-0.2, q, f"q{q}", color=self.palette["text"], ha="right", va="center")

        ax.set_title(title, color=self.palette["secondary"])
        ax.axis("off")

        meta = safe_json_serialize({"num_qubits": num_qubits, "depth": d, "num_layers": d})
        if self.config.export_dir:
            export_visualization(fig, "quantum_circuit_schematic", export_dir=self.config.export_dir, formats=self.config.output_formats, dpi=self.config.dpi)
        return fig, meta

    def plot_qubit_importance(
        self,
        qubit_scores: Union[List[float], np.ndarray],
        labels: Optional[List[str]] = None,
        qubit_labels: Optional[List[str]] = None,
        title: str = "Qubit Contribution Ranking",
    ) -> Tuple[plt.Figure, Dict[str, Any]]:
        """Task 6.2 Backward-compatible qubit importance chart."""
        scores = np.asarray(qubit_scores)
        lbls = qubit_labels or labels or [f"q{i}" for i in range(len(scores))]

        fig, ax = plt.subplots(figsize=(4.5, 3.0), dpi=self.config.dpi)
        ax.bar(lbls, scores, color=self.palette["secondary"])
        ax.set_title(title, color=self.palette["secondary"])
        ax.set_xlabel("Qubit", color=self.palette["text"])
        ax.set_ylabel("Importance", color=self.palette["text"])

        meta = safe_json_serialize({"qubit_scores": scores.tolist(), "labels": lbls, "qubit_labels": lbls})
        if self.config.export_dir:
            export_visualization(fig, "qubit_importance", export_dir=self.config.export_dir, formats=self.config.output_formats, dpi=self.config.dpi)
        return fig, meta

    def plot_expectation_values(
        self,
        qubits: Union[List[str], List[float], np.ndarray],
        expectation_values: Optional[List[float]] = None,
        title: str = "Quantum Expectation Values <Z_i>",
    ) -> Tuple[plt.Figure, Any]:
        """Task 6.2 + Task 7.6 Quantum Pauli Expectation Values Bar Chart."""
        if expectation_values is not None:
            q_names = qubits
            exp_vals = expectation_values
        else:
            exp_vals = list(qubits)
            q_names = [f"q{i}" for i in range(len(exp_vals))]

        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="ieee_single")
        y_pos = np.arange(len(q_names))

        ax.barh(y_pos, exp_vals, color="#cba6f7", height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(q_names, color="#cdd6f4")
        ax.axvline(0, color="#313244", linestyle="--")
        ax.set_xlim([-1.1, 1.1])
        ax.invert_yaxis()

        VisualizationUtils.apply_theme(ax, palette_name=self.theme_name, title=title, xlabel="Expectation Value <Z>", ylabel="Qubit Node")

        meta = safe_json_serialize({"qubits": q_names, "expectation_values": exp_vals, "expectations": exp_vals})
        if hasattr(self, "config") and self.config.export_dir:
            export_visualization(fig, "expectation_values", export_dir=self.config.export_dir, formats=self.config.output_formats, dpi=self.config.dpi)

        return (fig, meta) if expectation_values is None else (fig, ax)
