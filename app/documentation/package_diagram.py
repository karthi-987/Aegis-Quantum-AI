"""
Package Diagram Generator Module for Aegis Quantum AI (Task 6.2 - Module 6).

Generates UML Package diagrams illustrating package hierarchy, dependencies, imports, and layered architecture.
"""

from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from app.documentation.documentation_utils import UMLMetadata, build_uml_caption


class PackageDiagramGenerator:
    """
    Generates UML Package Diagrams for repository modularity.
    """

    def get_plantuml_code(self) -> str:
        return """
@startuml Package_Diagram
package "app.core" {
    [logging]
    [config]
}

package "app.ai.model" {
    [aegis_quantum_ai]
    [classical_branch]
    [quantum_branch]
    [fusion_layer]
}

package "app.training" {
    [engine]
    [data]
    [config as train_config]
}

package "app.benchmark" {
    [profilers]
    [runner]
}

package "app.explainability" {
    [explainer]
    [shap_lime]
}

package "app.pipeline" {
    [research_pipeline]
    [automation]
}

package "app.publication" {
    [figure_generator]
}

package "app.documentation" {
    [uml_generator]
}

"app.ai.model" ..> "app.core" : imports
"app.training" ..> "app.ai.model" : trains
"app.benchmark" ..> "app.ai.model" : profiles
"app.explainability" ..> "app.ai.model" : interprets
"app.pipeline" ..> "app.training" : orchestrates
"app.pipeline" ..> "app.benchmark"
"app.pipeline" ..> "app.explainability"
"app.publication" ..> "app.pipeline"
"app.documentation" ..> "app.publication"
@enduml
"""

    def get_mermaid_code(self) -> str:
        return """
graph TD
    subgraph Package Hierarchy
        Core[app.core]
        AI[app.ai.model]
        Train[app.training]
        Bench[app.benchmark]
        XAI[app.explainability]
        Pipe[app.pipeline]
        Pub[app.publication]
        Doc[app.documentation]
    end

    AI --> Core
    Train --> AI
    Bench --> AI
    XAI --> AI
    Pipe --> Train
    Pipe --> Bench
    Pipe --> XAI
    Pub --> Pipe
    Doc --> Pub
"""

    def generate_diagram_figure(self) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        pkgs = [
            (2.0, 5.0, 1.8, 0.8, "app.core", "#f5f5f5", "#666666"),
            (5.0, 5.0, 2.0, 0.8, "app.ai.model", "#e6f2ff", "#1f77b4"),
            (8.0, 5.0, 1.8, 0.8, "app.training", "#fce8e6", "#d62728"),
            (2.0, 3.0, 2.0, 0.8, "app.benchmark", "#e6f4ea", "#2ca02c"),
            (5.0, 3.0, 2.2, 0.8, "app.explainability", "#fef7e0", "#ff7f0e"),
            (8.0, 3.0, 1.8, 0.8, "app.pipeline", "#ffffff", "#333333"),
            (3.5, 1.0, 2.2, 0.8, "app.publication", "#ffffff", "#333333"),
            (6.5, 1.0, 2.4, 0.8, "app.documentation", "#ffffff", "#333333"),
        ]

        for x, y, w, h, text, fc, ec in pkgs:
            # Package tab
            tab = patches.Rectangle((x - w / 2.0, y + h / 2.0 - 0.05), w * 0.4, 0.15, facecolor=ec, edgecolor=ec, zorder=3)
            ax.add_patch(tab)

            box = patches.FancyBboxPatch((x - w / 2.0, y - h / 2.0), w, h, boxstyle="square,pad=0.02", facecolor=fc, edgecolor=ec, lw=1.2, zorder=2)
            ax.add_patch(box)
            ax.text(x, y, text, ha="center", va="center", fontsize=7, fontweight="bold", zorder=4)

        # Arrows
        lines = [
            ((5.0, 4.6), (2.0, 4.6)),
            ((8.0, 4.6), (5.0, 4.6)),
            ((2.0, 3.4), (5.0, 4.6)),
            ((5.0, 3.4), (5.0, 4.6)),
            ((8.0, 3.4), (8.0, 4.6)),
            ((3.5, 1.4), (8.0, 2.6)),
            ((6.5, 1.4), (3.5, 1.4)),
        ]
        for start, end in lines:
            ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0, linestyle="--"), zorder=1)

        ax.set_title("Aegis Quantum AI: Package Dependency Hierarchy Diagram", fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()
        return fig

    def generate(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        puml = self.get_plantuml_code()
        mmd = self.get_mermaid_code()
        fig = self.generate_diagram_figure()
        meta = UMLMetadata(
            diagram_id="Package_Diagram",
            diagram_type="package",
            title="Package Dependency Architecture",
            caption=build_uml_caption("Package_Diagram", "Package Architecture", "UML Package diagram illustrating component encapsulation, import hierarchy, and architectural layering."),
            tags=["package", "architecture"],
        )
        return puml, mmd, fig, meta
