"""
State Diagram Generator Module for Aegis Quantum AI (Task 6.2 - Module 7).

Generates UML State Machine diagrams for Training Lifecycle, Pipeline Execution, and Experiment Tracking.
"""

from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from app.documentation.documentation_utils import UMLMetadata, build_uml_caption


class StateDiagramGenerator:
    """
    Generates UML State Machine Diagrams for lifecycle state transitions.
    """

    def get_plantuml_code(self) -> str:
        return """
@startuml State_Diagram
[*] --> Uninitialized

Uninitialized --> DataLoaded : setup_pipeline()
DataLoaded --> Training : fit()

state Training {
    [*] --> ForwardPass
    ForwardPass --> BackwardPass : compute_loss()
    BackwardPass --> Validation : epoch_complete
    Validation --> ForwardPass : next_epoch
}

Training --> Checkpointed : save_best()
Training --> Failed : error_encountered
Training --> EarlyStopped : patience_exceeded

Checkpointed --> Evaluated : evaluate()
Evaluated --> Finished : export_summary()

Failed --> [*]
Finished --> [*]
@enduml
"""

    def get_mermaid_code(self) -> str:
        return """
stateDiagram-v2
    [*] --> Uninitialized
    Uninitialized --> DataLoaded: load_data()
    DataLoaded --> Training: fit()

    state Training {
        [*] --> Forward
        Forward --> Backward: compute_loss()
        Backward --> Validation: epoch_end
        Validation --> Forward: next_epoch
    }

    Training --> Checkpointed: best_loss
    Training --> EarlyStopped: patience_exceeded
    Checkpointed --> Evaluated: test_eval()
    Evaluated --> [*]
"""

    def generate_diagram_figure(self) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        # Initial / Final states
        ax.plot(0.8, 3.0, "o", color="#333333", markersize=14, zorder=3)
        ax.plot(9.2, 3.0, "o", color="#333333", markersize=14, zorder=3)

        states = [
            (2.2, 3.0, 1.4, 0.8, "State:\nUninitialized", "#ffffff", "#333333"),
            (4.0, 3.0, 1.4, 0.8, "State:\nTraining", "#e6f2ff", "#1f77b4"),
            (5.8, 4.5, 1.4, 0.8, "State:\nCheckpointed", "#e6f4ea", "#2ca02c"),
            (5.8, 1.5, 1.4, 0.8, "State:\nEarlyStopped", "#fce8e6", "#d62728"),
            (7.8, 3.0, 1.4, 0.8, "State:\nEvaluated", "#fef7e0", "#ff7f0e"),
        ]

        for x, y, w, h, text, fc, ec in states:
            box = patches.FancyBboxPatch((x - w / 2.0, y - h / 2.0), w, h, boxstyle="round,pad=0.04", facecolor=fc, edgecolor=ec, lw=1.2, zorder=2)
            ax.add_patch(box)
            ax.text(x, y, text, ha="center", va="center", fontsize=7, fontweight="bold", zorder=4)

        # Transitions
        transitions = [
            ((0.8, 3.0), (1.5, 3.0), ""),
            ((2.9, 3.0), (3.3, 3.0), "init"),
            ((4.7, 3.3), (5.1, 4.2), "best_loss"),
            ((4.7, 2.7), (5.1, 1.8), "patience"),
            ((6.5, 4.2), (7.1, 3.3), "evaluate"),
            ((6.5, 1.8), (7.1, 2.7), "finish"),
            ((8.5, 3.0), (9.2, 3.0), "done"),
        ]
        for start, end, label in transitions:
            ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0), zorder=1)

        ax.set_title("Aegis Quantum AI: Training Lifecycle State Machine", fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()
        return fig

    def generate(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        puml = self.get_plantuml_code()
        mmd = self.get_mermaid_code()
        fig = self.generate_diagram_figure()
        meta = UMLMetadata(
            diagram_id="State_Diagram",
            diagram_type="state",
            title="Training Lifecycle State Machine",
            caption=build_uml_caption("State_Diagram", "State Machine Diagram", "UML State Machine diagram detailing training lifecycle states from Uninitialized to Checkpointed, Evaluated, and Finished."),
            tags=["state", "lifecycle"],
        )
        return puml, mmd, fig, meta
