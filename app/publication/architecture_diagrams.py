"""
Architecture Diagrams Generator for Aegis Quantum AI (Task 6.1 - Module 1).

Generates high-quality vector block diagrams for:
1. Overall Aegis Quantum AI System Architecture
2. Classical Branch (Dense / Transformer / Compression)
3. Quantum Branch (Parameterised Quantum Circuit / Entanglement)
4. Hybrid Quantum-Classical Fusion Layer
5. Training Pipeline & Loss Propagation
6. Research Pipeline Lifecycle
7. Edge/SOC Deployment Architecture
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


class ArchitectureDiagramGenerator:
    """
    Generates publication-quality schematic diagrams for Aegis Quantum AI architectures.
    """

    def __init__(self, style_config: Optional[Any] = None) -> None:
        self.style_config = apply_ieee_style(style_config)

    def draw_rounded_box(
        self,
        ax: plt.Axes,
        xy: Tuple[float, float],
        width: float,
        height: float,
        text: str,
        facecolor: str = "#e6f2ff",
        edgecolor: str = "#1f77b4",
        textcolor: str = "#000000",
        fontsize: int = 8,
        fontweight: str = "bold",
        subtext: Optional[str] = None,
    ) -> patches.FancyBboxPatch:
        """Helper to draw styled rounded block diagrams."""
        box = patches.FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=1.2,
            facecolor=facecolor,
            edgecolor=edgecolor,
            zorder=2,
        )
        ax.add_patch(box)

        cx = xy[0] + width / 2.0
        cy = xy[1] + height / 2.0 if subtext is None else xy[1] + height * 0.6

        ax.text(
            cx,
            cy,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=fontweight,
            color=textcolor,
            zorder=3,
        )

        if subtext:
            ax.text(
                cx,
                xy[1] + height * 0.25,
                subtext,
                ha="center",
                va="center",
                fontsize=fontsize - 2,
                color="#444444",
                style="italic",
                zorder=3,
            )

        return box

    def draw_arrow(
        self,
        ax: plt.Axes,
        start: Tuple[float, float],
        end: Tuple[float, float],
        label: Optional[str] = None,
        color: str = "#333333",
        style: str = "->",
        lw: float = 1.2,
    ) -> None:
        """Helper to draw connection arrows between diagram blocks."""
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(
                arrowstyle=style,
                color=color,
                lw=lw,
                shrinkA=2,
                shrinkB=2,
                mutation_scale=12,
            ),
            zorder=1,
        )
        if label:
            mx = (start[0] + end[0]) / 2.0
            my = (start[1] + end[1]) / 2.0 + 0.02
            ax.text(
                mx,
                my,
                label,
                ha="center",
                va="bottom",
                fontsize=7,
                color="#555555",
                zorder=4,
            )

    def generate_system_architecture(
        self,
        output_dir: str = "publication_figures",
        figure_id: str = "Figure_1_System_Architecture",
        dpi: int = 300,
    ) -> Tuple[plt.Figure, FigureMetadata]:
        """
        Generates Figure 1: Overall Aegis Quantum AI Hybrid Architecture.
        """
        fig, ax = plt.subplots(figsize=(7.16, 4.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        # 1. Input Features
        self.draw_rounded_box(
            ax, (0.3, 2.25), 1.2, 1.5, "Network Traffic\nFeatures", facecolor="#f5f5f5", edgecolor="#666666", subtext="(x ∈ R⁴⁰)"
        )

        # Arrow to split
        self.draw_arrow(ax, (1.5, 3.0), (2.1, 3.0))

        # Split Point
        ax.plot(2.1, 3.0, "o", color="#333333", markersize=5, zorder=4)
        self.draw_arrow(ax, (2.1, 3.0), (2.6, 4.3))
        self.draw_arrow(ax, (2.1, 3.0), (2.6, 1.7))

        # 2. Classical Branch
        self.draw_rounded_box(
            ax, (2.6, 3.6), 2.2, 1.4, "Classical Branch", facecolor="#e6f2ff", edgecolor=IEEE_COLORS["blue"], subtext="Dense / Transformer\n(Embedding: 32-dim)"
        )

        # 3. Quantum Branch
        self.draw_rounded_box(
            ax, (2.6, 1.0), 2.2, 1.4, "Quantum Branch", facecolor="#fce8e6", edgecolor=IEEE_COLORS["red"], subtext="Angle Encoding + PQC\n(8 Qubits, Cz Entangle)"
        )

        # Arrows to Fusion
        self.draw_arrow(ax, (4.8, 4.3), (5.5, 3.3))
        self.draw_arrow(ax, (4.8, 1.7), (5.5, 2.7))

        # 4. Hybrid Fusion Layer
        self.draw_rounded_box(
            ax, (5.5, 2.25), 1.8, 1.5, "Hybrid Fusion\nLayer", facecolor="#e6f4ea", edgecolor=IEEE_COLORS["green"], subtext="Concat + Attention\nResidual Connection"
        )

        self.draw_arrow(ax, (7.3, 3.0), (7.9, 3.0))

        # 5. Classifier Head
        self.draw_rounded_box(
            ax, (7.9, 2.25), 1.6, 1.5, "Threat\nClassifier", facecolor="#fef7e0", edgecolor=IEEE_COLORS["orange"], subtext="Softmax / Logits\n(5 Classes)"
        )

        ax.set_title("Aegis Quantum AI: Hybrid Quantum-Classical Intrusion Detection Architecture", fontsize=10, fontweight="bold", pad=12)

        meta = FigureMetadata(
            figure_id=figure_id,
            figure_number=1,
            title="System Architecture",
            caption=build_caption(1, "Aegis Quantum AI System Architecture", "Hybrid dual-branch pipeline coupling a classical deep representation network with an 8-qubit PQC quantum branch via attention fusion."),
            width_in=7.16,
            height_in=4.5,
            dpi=dpi,
            tags=["architecture", "quantum", "classical", "system"],
        )

        export_figure(fig, output_dir, figure_id, dpi=dpi, metadata=meta)
        return fig, meta
