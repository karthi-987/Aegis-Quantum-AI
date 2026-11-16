"""
Circuit Visualizer Module for Aegis Quantum AI (Task 7.6).

Defines CircuitVisualizer rendering Variational Quantum Circuit (VQC) qubit wires, rotation gates, and CNOT entanglers.
"""

from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt

from app.visualization.visualization_utils import VisualizationUtils


class CircuitVisualizer:
    """
    Variational Quantum Circuit (VQC) Architecture Diagram Generator.
    """

    def __init__(self, theme_name: str = "catppuccin"):
        self.theme_name = theme_name

    def render_circuit_diagram(
        self, num_qubits: int = 4, depth: int = 2, title: str = "Variational Quantum Circuit (VQC)"
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Renders 2D Quantum Circuit Diagram with Qubit Wires, Rotation Gates, and CNOT Entanglers."""
        fig, ax = VisualizationUtils.get_figure(palette_name=self.theme_name, size_preset="wide")

        ax.set_xlim([0, depth * 4 + 3])
        ax.set_ylim([-0.5, num_qubits - 0.5])
        ax.invert_yaxis()

        # Draw Qubit Wires
        for q in range(num_qubits):
            ax.hlines(q, 0, depth * 4 + 2, colors="#89b4fa", linewidth=2)
            ax.text(-0.3, q, f"|q_{q}⟩", color="#cba6f7", fontsize=11, va="center", ha="right", fontweight="bold")

        # Draw Gates & Entangling Layers
        for d in range(depth):
            x_offset = d * 4 + 1.5

            # Rotation Gates
            for q in range(num_qubits):
                rect = plt.Rectangle((x_offset - 0.5, q - 0.3), 1.0, 0.6, facecolor="#313244", edgecolor="#89b4fa", linewidth=1.5)
                ax.add_patch(rect)
                ax.text(x_offset, q, "Ry(θ)", color="#cdd6f4", fontsize=9, ha="center", va="center", fontweight="bold")

            # CNOT Entanglers (Ring topology)
            x_cnot = x_offset + 1.5
            for q in range(num_qubits - 1):
                ax.vlines(x_cnot, q, q + 1, colors="#a6e3a1", linewidth=1.5)
                ax.plot(x_cnot, q, "o", color="#a6e3a1", markersize=6)
                ax.plot(x_cnot, q + 1, "o", color="#a6e3a1", markersize=8, fillstyle="none")

        # Measurement Nodes
        x_meas = depth * 4 + 1.8
        for q in range(num_qubits):
            rect = plt.Rectangle((x_meas - 0.3, q - 0.3), 0.6, 0.6, facecolor="#f38ba8", edgecolor="#ffffff", linewidth=1.5)
            ax.add_patch(rect)
            ax.text(x_meas, q, "M", color="#ffffff", fontsize=9, ha="center", va="center", fontweight="bold")

        ax.axis("off")
        ax.set_title(f"{title} (Qubits: {num_qubits}, Depth: {depth})", color="#cba6f7", fontsize=11, fontweight="bold")
        return fig, ax
