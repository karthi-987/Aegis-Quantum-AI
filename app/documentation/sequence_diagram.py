"""
Sequence Diagram Generator Module for Aegis Quantum AI (Task 6.2 - Module 2).

Generates UML Sequence diagrams for Training Lifecycle, Inference Lifecycle, and Research Pipeline execution.
"""

from typing import Tuple, Dict, Any, List
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from app.documentation.documentation_utils import UMLMetadata, build_uml_caption


class SequenceDiagramGenerator:
    """
    Generates UML Sequence Diagrams for Aegis Quantum AI execution flows.
    """

    def get_training_plantuml(self) -> str:
        return """
@startuml Sequence_Training
autonumber
actor Researcher
participant "AegisTrainer" as Trainer
participant "AegisDataPipeline" as Data
participant "AegisQuantumAI" as Model
participant "ExperimentTracker" as Tracker
participant "CheckpointManager" as Checkpoint

Researcher -> Trainer : fit()
activate Trainer
Trainer -> Data : setup_pipeline()
activate Data
Data --> Trainer : train_loader, val_loader
deactivate Data

loop for epoch in 1..epochs
    Trainer -> Model : forward(x_batch)
    activate Model
    Model --> Trainer : logits
    deactivate Model
    Trainer -> Trainer : compute_loss() & backward()
    Trainer -> Tracker : log_training(epoch, metrics)
end

Trainer -> Checkpoint : save_checkpoint()
Trainer --> Researcher : fit_summary
deactivate Trainer
@startuml
"""

    def get_training_mermaid(self) -> str:
        return """
sequenceDiagram
    autonumber
    actor R as Researcher
    participant T as AegisTrainer
    participant D as DataPipeline
    participant M as AegisQuantumAI
    participant E as ExpTracker

    R->>T: fit()
    T->>D: setup_pipeline()
    D-->>T: DataLoaders
    loop Each Epoch
        T->>M: forward(batch)
        M-->>T: logits
        T->>T: loss.backward() & optimizer.step()
        T->>E: log_metrics()
    end
    T-->>R: Training Summary
"""

    def get_inference_plantuml(self) -> str:
        return """
@startuml Sequence_Inference
autonumber
actor SOC_Analyst as User
participant "API / InferenceEngine" as Engine
participant "FeatureScaler" as Scaler
participant "AegisQuantumAI" as Model
participant "AegisExplainer" as XAI

User -> Engine : predict(network_packet)
activate Engine
Engine -> Scaler : transform(raw_features)
Scaler --> Engine : x_tensor
Engine -> Model : forward(x_tensor)
activate Model
Model --> Engine : probabilities, threat_class
deactivate Model

opt explain == True
    Engine -> XAI : explain(x_tensor)
    XAI --> Engine : shap_values, lime_exp
end

Engine --> User : ThreatAlert(class, prob, explanation)
deactivate Engine
@startuml
"""

    def get_inference_mermaid(self) -> str:
        return """
sequenceDiagram
    autonumber
    actor Analyst
    participant API
    participant Model as AegisQuantumAI
    participant XAI as AegisExplainer

    Analyst->>API: predict(packet)
    API->>Model: forward(tensor)
    Model-->>API: logits / threat_class
    opt Explainable AI
        API->>XAI: explain(tensor)
        XAI-->>API: SHAP / LIME values
    end
    API-->>Analyst: Threat Alert & Report
"""

    def generate_diagram_figure(self, title: str) -> plt.Figure:
        """Renders sequence lifeline diagram via matplotlib."""
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        actors = ["Researcher", "Trainer", "DataPipeline", "AegisModel", "Tracker"]
        x_coords = [1.0, 3.0, 5.0, 7.0, 9.0]

        for x, actor in zip(x_coords, actors):
            ax.plot([x, x], [1.0, 5.0], "k--", lw=1.0, zorder=1)
            box = patches.FancyBboxPatch((x - 0.75, 5.0), 1.5, 0.6, boxstyle="round,pad=0.02", facecolor="#e6f2ff", edgecolor="#1f77b4", zorder=2)
            ax.add_patch(box)
            ax.text(x, 5.3, actor, ha="center", va="center", fontsize=8, fontweight="bold", zorder=3)

        # Sequence arrows
        messages = [
            (1.0, 3.0, 4.5, "fit()"),
            (3.0, 5.0, 4.0, "setup_pipeline()"),
            (5.0, 3.0, 3.5, "dataloaders"),
            (3.0, 7.0, 2.8, "forward(batch)"),
            (7.0, 3.0, 2.3, "logits"),
            (3.0, 9.0, 1.8, "log_metrics()"),
            (3.0, 1.0, 1.3, "fit_summary"),
        ]

        for x1, x2, y, msg in messages:
            ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0, shrinkA=2, shrinkB=2), zorder=4)
            ax.text((x1 + x2) / 2.0, y + 0.1, msg, ha="center", va="bottom", fontsize=7, zorder=5)

        ax.set_title(f"Aegis Quantum AI: {title}", fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()
        return fig

    def generate_training(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        puml = self.get_training_plantuml()
        mmd = self.get_training_mermaid()
        fig = self.generate_diagram_figure("Training Lifecycle Sequence Diagram")
        meta = UMLMetadata(
            diagram_id="Sequence_Training",
            diagram_type="sequence",
            title="Training Lifecycle Sequence",
            caption=build_uml_caption("Sequence_Training", "Training Sequence", "UML Sequence diagram depicting interaction between AegisTrainer, DataPipeline, AegisQuantumAI, and ExperimentTracker."),
            tags=["sequence", "training"],
        )
        return puml, mmd, fig, meta

    def generate_inference(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        puml = self.get_inference_plantuml()
        mmd = self.get_inference_mermaid()
        fig = self.generate_diagram_figure("Inference Lifecycle Sequence Diagram")
        meta = UMLMetadata(
            diagram_id="Sequence_Inference",
            diagram_type="sequence",
            title="Inference Lifecycle Sequence",
            caption=build_uml_caption("Sequence_Inference", "Inference Sequence", "UML Sequence diagram depicting SOC Analyst interaction with API, Feature Scaler, AegisModel, and XAI Explainer."),
            tags=["sequence", "inference"],
        )
        return puml, mmd, fig, meta
