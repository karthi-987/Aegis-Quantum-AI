"""
Pipeline Visualizer Module for Aegis Quantum AI (Task 6.1 - Module 2).

Generates vector flow diagrams for:
1. Complete Pipeline Flow
2. Training Workflow
3. Inference Workflow
4. Data Preprocessing Pipeline
5. Quantum Circuit Execution Flow
"""

from typing import Dict, Any, Optional, Tuple, List
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from app.publication.publication_utils import (
    apply_ieee_style,
    export_figure,
    FigureMetadata,
    IEEE_COLORS,
    build_caption,
)


class PipelineVisualizer:
    """
    Visualizes operational flows and pipelines for IEEE publications.
    """

    def __init__(self, style_config: Optional[Any] = None) -> None:
        self.style_config = apply_ieee_style(style_config)

    def draw_step(
        self,
        ax: plt.Axes,
        xy: Tuple[float, float],
        width: float,
        height: float,
        step_num: int,
        title: str,
        desc: str,
        color: str = "#1f77b4",
    ) -> None:
        """Helper to render a workflow step block."""
        box = patches.FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            linewidth=1.0,
            facecolor="#ffffff",
            edgecolor=color,
            zorder=2,
        )
        ax.add_patch(box)

        # Header bar
        header = patches.FancyBboxPatch(
            (xy[0], xy[1] + height * 0.7),
            width,
            height * 0.3,
            boxstyle="square,pad=0",
            linewidth=0,
            facecolor=color,
            zorder=3,
        )
        ax.add_patch(header)

        ax.text(
            xy[0] + width / 2.0,
            xy[1] + height * 0.85,
            f"Step {step_num}: {title}",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#ffffff",
            zorder=4,
        )

        ax.text(
            xy[0] + width / 2.0,
            xy[1] + height * 0.35,
            desc,
            ha="center",
            va="center",
            fontsize=7,
            color="#333333",
            zorder=4,
        )

    def generate_training_pipeline_figure(
        self,
        output_dir: str = "publication_figures",
        figure_id: str = "Figure_2_Training_Pipeline",
        dpi: int = 300,
    ) -> Tuple[plt.Figure, FigureMetadata]:
        """
        Generates Figure 2: End-to-End Aegis Training Pipeline Workflow.
        """
        fig, ax = plt.subplots(figsize=(7.16, 4.0))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5)
        ax.axis("off")

        steps = [
            (1, "Data Loading", "NSL-KDD Dataset\nPreprocessing & Scaler", IEEE_COLORS["blue"]),
            (2, "Batch Sampling", "Balanced Sampler\nDataLoader Setup", IEEE_COLORS["cyan"]),
            (3, "Forward Pass", "Classical & PQC\nAttention Fusion", IEEE_COLORS["purple"]),
            (4, "Loss & Backward", "Focal / CE Loss\nAdamW Optimizer", IEEE_COLORS["red"]),
            (5, "Checkpointing", "Best Model Saving\nEarly Stopping", IEEE_COLORS["green"]),
        ]

        w, h = 1.6, 2.2
        y = 1.4

        for i, (s_num, title, desc, col) in enumerate(steps):
            x = 0.3 + i * 1.9
            self.draw_step(ax, (x, y), w, h, s_num, title, desc, color=col)

            if i < len(steps) - 1:
                ax.annotate(
                    "",
                    xy=(x + w + 0.3, y + h / 2.0),
                    xytext=(x + w, y + h / 2.0),
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2, mutation_scale=10),
                    zorder=1,
                )

        ax.set_title("Aegis Quantum AI: End-to-End Training Lifecycle Pipeline", fontsize=10, fontweight="bold", pad=12)

        meta = FigureMetadata(
            figure_id=figure_id,
            figure_number=2,
            title="Training Pipeline Workflow",
            caption=build_caption(2, "Training Pipeline Workflow", "Sequential stages of data ingest, sampling, forward PQC execution, backward loss propagation, and checkpoint management."),
            width_in=7.16,
            height_in=4.0,
            dpi=dpi,
            tags=["pipeline", "training", "workflow"],
        )

        export_figure(fig, output_dir, figure_id, dpi=dpi, metadata=meta)
        return fig, meta

    def generate_quantum_pipeline_figure(
        self,
        output_dir: str = "publication_figures",
        figure_id: str = "Figure_3_Quantum_Pipeline",
        dpi: int = 300,
    ) -> Tuple[plt.Figure, FigureMetadata]:
        """
        Generates Figure 3: Quantum Circuit Execution Pipeline.
        """
        fig, ax = plt.subplots(figsize=(7.16, 3.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")

        # Quantum circuit wire representation
        for q in range(4):
            qy = 3.0 - q * 0.7
            ax.text(0.2, qy, f"|q_{q}⟩", va="center", ha="right", fontsize=9, fontweight="bold")
            ax.plot([0.3, 9.5], [qy, qy], color="#888888", lw=1.0, zorder=1)

            # Angle Encoding Gates
            enc_box = patches.Rectangle((1.0, qy - 0.2), 0.8, 0.4, facecolor="#e6f2ff", edgecolor=IEEE_COLORS["blue"], zorder=2)
            ax.add_patch(enc_box)
            ax.text(1.4, qy, f"R_y(x_{q})", va="center", ha="center", fontsize=7)

            # PQC Variational Gates
            pqc_box = patches.Rectangle((3.5, qy - 0.2), 0.8, 0.4, facecolor="#fce8e6", edgecolor=IEEE_COLORS["red"], zorder=2)
            ax.add_patch(pqc_box)
            ax.text(3.9, qy, f"R_z(θ_{q})", va="center", ha="center", fontsize=7)

            # Measurement
            meas_box = patches.Rectangle((8.0, qy - 0.2), 0.8, 0.4, facecolor="#e6f4ea", edgecolor=IEEE_COLORS["green"], zorder=2)
            ax.add_patch(meas_box)
            ax.text(8.4, qy, "⟨Z⟩", va="center", ha="center", fontsize=8, fontweight="bold")

        # Entangling CZ gates
        for q in range(3):
            qy1 = 3.0 - q * 0.7
            qy2 = 3.0 - (q + 1) * 0.7
            cx = 5.8 + q * 0.5
            ax.plot([cx, cx], [qy1, qy2], color=IEEE_COLORS["purple"], lw=1.5, zorder=3)
            ax.plot(cx, qy1, "o", color=IEEE_COLORS["purple"], markersize=5, zorder=4)
            ax.plot(cx, qy2, "o", color=IEEE_COLORS["purple"], markersize=5, zorder=4)

        ax.set_title("Aegis Quantum Branch: Angle Encoding, PQC & Entanglement Circuit", fontsize=10, fontweight="bold", pad=12)

        meta = FigureMetadata(
            figure_id=figure_id,
            figure_number=3,
            title="Quantum Execution Pipeline",
            caption=build_caption(3, "Quantum Execution Circuit Flow", "Parametend quantum circuit (PQC) illustrating feature angle encoding, rotational variational layers, linear CZ entanglement, and Pauli-Z expectation measurements."),
            width_in=7.16,
            height_in=3.5,
            dpi=dpi,
            tags=["quantum", "circuit", "pqc"],
        )

        export_figure(fig, output_dir, figure_id, dpi=dpi, metadata=meta)
        return fig, meta
