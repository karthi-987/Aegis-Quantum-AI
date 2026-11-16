"""
Activity Diagram Generator Module for Aegis Quantum AI (Task 6.2 - Module 3).

Generates UML Activity diagrams for Training, Prediction, Evaluation, Benchmarking, and Pipeline execution.
"""

from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from app.documentation.documentation_utils import UMLMetadata, build_uml_caption


class ActivityDiagramGenerator:
    """
    Generates UML Activity Diagrams for operational workflows.
    """

    def get_training_activity_plantuml(self) -> str:
        return """
@startuml Activity_Training
start
:Load Raw CSV & Preprocess;
:Validate Schema & Scale Features;
:Instantiate PyTorch DataLoaders;
:Initialize AegisQuantumAI Model;

repeat
    :Fetch Next Batch;
    :Classical Feature Embedding;
    :Quantum Angle Encoding & PQC;
    :Attention Fusion & Classification;
    :Compute Loss (CrossEntropy/Focal);
    :Backpropagate & Update Weights;
repeat while (Epochs Remaining?) is (yes)
->no;

:Evaluate on Test Dataset;
:Save Best Checkpoint;
stop
@enduml
"""

    def get_training_activity_mermaid(self) -> str:
        return """
flowchart TD
    Start([Start Training]) --> Load[Load & Preprocess Data]
    Load --> Dataloader[Build DataLoaders]
    Dataloader --> Init[Initialize AegisQuantumAI]
    Init --> Batch[Fetch Batch]
    Batch --> Forward[Classical & PQC Forward Pass]
    Forward --> Fusion[Residual Attention Fusion]
    Fusion --> Loss[Compute Loss & Backprop]
    Loss --> Check{Epochs Left?}
    Check -- Yes --> Batch
    Check -- No --> Eval[Evaluate Best Checkpoint]
    Eval --> End([End Training])
"""

    def get_inference_activity_plantuml(self) -> str:
        return """
@startuml Activity_Inference
start
:Receive Live Network Packet;
:Extract 40 Traffic Features;
:Apply MinMax / Standard Scaler;

fork
    :Pass to Classical Dense Branch;
fork again
    :Pass to Quantum PQC Branch;
end fork

:Execute Residual Attention Fusion;
:Softmax Classification Logits;

if (Threat Detected?) then (yes)
    :Trigger High-Priority SOC Alert;
    :Generate SHAP/LIME Explanation;
else (no)
    :Log Normal Packet Event;
endif
stop
@enduml
"""

    def get_inference_activity_mermaid(self) -> str:
        return """
flowchart TD
    Start([Receive Packet]) --> Scale[Scale Features]
    Scale --> Classical[Classical Branch]
    Scale --> Quantum[Quantum Branch]
    Classical --> Fusion[Attention Fusion]
    Quantum --> Fusion
    Fusion --> Classify[Classify Logits]
    Classify --> Decision{Threat?}
    Decision -- Yes --> Alert[Trigger SOC Alert & XAI]
    Decision -- No --> Log[Log Normal Event]
    Alert --> End([Stop])
    Log --> End
"""

    def generate_diagram_figure(self, title: str) -> plt.Figure:
        """Renders activity diagram via matplotlib flowchart boxes."""
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        # Start / End nodes
        ax.plot(1.0, 3.0, "o", color="#333333", markersize=14, zorder=3)
        ax.plot(9.0, 3.0, "o", color="#333333", markersize=14, zorder=3)

        steps = [
            (2.2, 3.0, 1.4, 0.8, "Load & Scale\nDataset", "#e6f2ff", "#1f77b4"),
            (4.0, 3.0, 1.4, 0.8, "Forward Pass\n(Classical & PQC)", "#fce8e6", "#d62728"),
            (5.8, 3.0, 1.4, 0.8, "Attention\nFusion Layer", "#e6f4ea", "#2ca02c"),
            (7.6, 3.0, 1.4, 0.8, "Threat Class\n& XAI Export", "#fef7e0", "#ff7f0e"),
        ]

        for x, y, w, h, text, fc, ec in steps:
            box = patches.FancyBboxPatch((x - w / 2.0, y - h / 2.0), w, h, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, zorder=2)
            ax.add_patch(box)
            ax.text(x, y, text, ha="center", va="center", fontsize=7, fontweight="bold", zorder=4)

        # Flow arrows
        arrow_points = [(1.0, 1.5), (2.9, 3.3), (4.7, 5.1), (6.5, 6.9), (8.3, 9.0)]
        for i in range(len(arrow_points) - 1):
            x1, x2 = arrow_points[i][1], arrow_points[i + 1][0]
            ax.annotate("", xy=(x2, 3.0), xytext=(x1, 3.0), arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2), zorder=1)

        ax.set_title(f"Aegis Quantum AI: {title}", fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()
        return fig

    def generate_training(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        puml = self.get_training_activity_plantuml()
        mmd = self.get_training_activity_mermaid()
        fig = self.generate_diagram_figure("Training Workflow Activity Diagram")
        meta = UMLMetadata(
            diagram_id="Activity_Training",
            diagram_type="activity",
            title="Training Workflow Activity",
            caption=build_uml_caption("Activity_Training", "Training Activity Diagram", "UML Activity diagram detailing data ingestion, forward PQC execution, loss optimization loop, and evaluation."),
            tags=["activity", "training"],
        )
        return puml, mmd, fig, meta

    def generate_inference(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        puml = self.get_inference_activity_plantuml()
        mmd = self.get_inference_activity_mermaid()
        fig = self.generate_diagram_figure("Inference & Threat Alert Activity Diagram")
        meta = UMLMetadata(
            diagram_id="Activity_Inference",
            diagram_type="activity",
            title="Inference Activity Diagram",
            caption=build_uml_caption("Activity_Inference", "Inference Activity Diagram", "UML Activity diagram depicting parallel classical-quantum branch execution and SOC threat alert dispatching."),
            tags=["activity", "inference"],
        )
        return puml, mmd, fig, meta
