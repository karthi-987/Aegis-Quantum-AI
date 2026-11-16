"""
Deployment Diagram Generator Module for Aegis Quantum AI (Task 6.2 - Module 5).

Generates UML Deployment diagrams for Research Workstation, GPU Server, Quantum Simulator, Cloud REST API, and Database.
"""

from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from app.documentation.documentation_utils import UMLMetadata, build_uml_caption


class DeploymentDiagramGenerator:
    """
    Generates UML Deployment Diagrams for cloud, edge, and hybrid quantum nodes.
    """

    def get_plantuml_code(self) -> str:
        return """
@startuml Deployment_Diagram
node "Research Workstation" {
    [CLI / run_pipeline.py]
    [Jupyter Notebook]
}

node "GPU Compute Server (NVIDIA CUDA)" {
    [PyTorch C++ Backend]
    [AegisTrainer Runtime]
}

node "Quantum Simulator / QPU Node" {
    [Pennylane / Qiskit Engine]
    [PQC State Simulator]
}

node "Cloud SOC Infrastructure" {
    [FastAPI / REST Endpoint]
    [Streamlit Dashboard]
    database "PostgreSQL / MLflow Index" as DB
}

[CLI / run_pipeline.py] --> [AegisTrainer Runtime] : Trigger Pipeline
[AegisTrainer Runtime] --> [Pennylane / Qiskit Engine] : Execute PQC
[AegisTrainer Runtime] --> DB : Save Checkpoints
[FastAPI / REST Endpoint] --> [Streamlit Dashboard] : Serves Predictions
@enduml
"""

    def get_mermaid_code(self) -> str:
        return """
graph TD
    subgraph Research Workstation
        CLI[run_pipeline.py CLI]
    end

    subgraph GPU Compute Server
        PyTorch[PyTorch Engine]
        Trainer[AegisTrainer]
    end

    subgraph Quantum Node
        PQC[Pennylane Quantum Simulator]
    end

    subgraph Cloud Infrastructure
        API[FastAPI REST API]
        DB[(PostgreSQL / MLflow)]
        Dashboard[Streamlit Dashboard]
    end

    CLI --> Trainer
    Trainer --> PyTorch
    PyTorch --> PQC
    Trainer --> DB
    API --> Dashboard
"""

    def generate_diagram_figure(self) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        nodes = [
            (2.0, 4.5, 2.4, 1.2, "Node: Research Workstation\n[CLI / run_pipeline.py]", "#e6f2ff", "#1f77b4"),
            (6.5, 4.5, 2.6, 1.2, "Node: GPU Server (CUDA)\n[PyTorch + AegisTrainer]", "#fce8e6", "#d62728"),
            (2.0, 1.8, 2.4, 1.2, "Node: Quantum Simulator\n[Pennylane 8-Qubit PQC]", "#fef7e0", "#ff7f0e"),
            (6.5, 1.8, 2.6, 1.2, "Node: Cloud SOC Cluster\n[FastAPI + Streamlit + DB]", "#e6f4ea", "#2ca02c"),
        ]

        for x, y, w, h, text, fc, ec in nodes:
            box = patches.FancyBboxPatch((x - w / 2.0, y - h / 2.0), w, h, boxstyle="square,pad=0.04", facecolor=fc, edgecolor=ec, lw=1.2, zorder=2)
            ax.add_patch(box)
            ax.text(x, y, text, ha="center", va="center", fontsize=7, fontweight="bold", zorder=3)

        # Connection lines
        ax.annotate("", xy=(5.2, 4.5), xytext=(3.2, 4.5), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2), zorder=1)
        ax.annotate("", xy=(2.0, 2.4), xytext=(2.0, 3.9), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2), zorder=1)
        ax.annotate("", xy=(6.5, 2.4), xytext=(6.5, 3.9), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2), zorder=1)
        ax.annotate("", xy=(5.2, 1.8), xytext=(3.2, 1.8), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2), zorder=1)

        ax.set_title("Aegis Quantum AI: UML Deployment Node Topology", fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()
        return fig

    def generate(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        puml = self.get_plantuml_code()
        mmd = self.get_mermaid_code()
        fig = self.generate_diagram_figure()
        meta = UMLMetadata(
            diagram_id="Deployment_Diagram",
            diagram_type="deployment",
            title="System Deployment Architecture",
            caption=build_uml_caption("Deployment_Diagram", "Deployment Topology Diagram", "UML Deployment diagram mapping hardware nodes across Research Workstation, GPU CUDA Server, Quantum Simulator, and Cloud SOC."),
            tags=["deployment", "topology"],
        )
        return puml, mmd, fig, meta
