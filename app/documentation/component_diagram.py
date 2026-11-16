"""
Component Diagram Generator Module for Aegis Quantum AI (Task 6.2 - Module 4).

Generates UML Component diagrams for AI, Training, Benchmarking, Dashboard, XAI, and Experiment Tracking modules.
"""

from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from app.documentation.documentation_utils import UMLMetadata, build_uml_caption


class ComponentDiagramGenerator:
    """
    Generates UML Component Diagrams for system module architecture.
    """

    def get_plantuml_code(self) -> str:
        return """
@startuml Component_Diagram
skinparam componentStyle uml2

package "Aegis Core System" {
    [AI Module\n(AegisQuantumAI)] as AI
    [Training Module\n(AegisTrainer)] as Training
    [Benchmark Module\n(Latency/Memory)] as Bench
    [Explainability Module\n(SHAP/LIME/Saliency)] as XAI
    [Experiment Tracker\n(MLflow/W&B Sync)] as ExpTrack
    [Dashboard Module\n(Streamlit UI)] as UI
}

[Raw Dataset / CSV] --> Training
Training --> AI : Trains
AI --> Bench : Profiles
AI --> XAI : Explains
Training --> ExpTrack : Logs Run
Bench --> UI : Displays Metrics
XAI --> UI : Visualizes SHAP
@enduml
"""

    def get_mermaid_code(self) -> str:
        return """
graph TD
    subgraph Aegis Core System
        AI[AI Module: AegisQuantumAI]
        Train[Training Module: AegisTrainer]
        Bench[Benchmark Module]
        XAI[Explainability Module]
        Tracker[Experiment Tracker]
        UI[Dashboard UI]
    end

    Dataset[(Dataset / CSV)] --> Train
    Train --> AI
    AI --> Bench
    AI --> XAI
    Train --> Tracker
    Bench --> UI
    XAI --> UI
"""

    def generate_diagram_figure(self) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        components = [
            (2.0, 4.5, 2.2, 1.0, "[AI Module]\nAegisQuantumAI", "#e6f2ff", "#1f77b4"),
            (5.5, 4.5, 2.2, 1.0, "[Training Module]\nAegisTrainer", "#fce8e6", "#d62728"),
            (2.0, 2.5, 2.2, 1.0, "[Benchmark Module]\nLatency & Memory", "#e6f4ea", "#2ca02c"),
            (5.5, 2.5, 2.2, 1.0, "[Explainability]\nSHAP & LIME", "#fef7e0", "#ff7f0e"),
            (2.0, 0.5, 2.2, 1.0, "[Experiment Tracker]\nRuns & Artifacts", "#ffffff", "#333333"),
            (5.5, 0.5, 2.2, 1.0, "[Dashboard UI]\nInteractive Report", "#ffffff", "#333333"),
        ]

        for x, y, w, h, text, fc, ec in components:
            box = patches.FancyBboxPatch((x - w / 2.0, y - h / 2.0), w, h, boxstyle="square,pad=0.03", facecolor=fc, edgecolor=ec, lw=1.2, zorder=2)
            ax.add_patch(box)
            ax.text(x, y, text, ha="center", va="center", fontsize=7, fontweight="bold", zorder=3)

        # Connection lines
        lines = [
            ((5.5, 4.0), (2.0, 4.0)),
            ((2.0, 4.0), (2.0, 3.0)),
            ((5.5, 4.0), (5.5, 3.0)),
            ((5.5, 4.0), (2.0, 1.0)),
            ((2.0, 2.0), (5.5, 1.0)),
            ((5.5, 2.0), (5.5, 1.0)),
        ]
        for start, end in lines:
            ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0), zorder=1)

        ax.set_title("Aegis Quantum AI: UML Component Architecture Diagram", fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()
        return fig

    def generate(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        puml = self.get_plantuml_code()
        mmd = self.get_mermaid_code()
        fig = self.generate_diagram_figure()
        meta = UMLMetadata(
            diagram_id="Component_Diagram",
            diagram_type="component",
            title="System Component Architecture",
            caption=build_uml_caption("Component_Diagram", "System Component Diagram", "UML Component diagram outlining structural modules and interface dependencies across AI, Training, Benchmarking, XAI, and UI."),
            tags=["component", "architecture"],
        )
        return puml, mmd, fig, meta
