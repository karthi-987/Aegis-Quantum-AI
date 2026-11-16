"""
Class Diagram Generator Module for Aegis Quantum AI (Task 6.2 - Module 1).

Generates PlantUML, Mermaid, and Matplotlib vector class diagrams for all core
model components, training engine, benchmarking, explainability, and research pipeline.
"""

from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from app.documentation.documentation_utils import UMLMetadata, build_uml_caption


class ClassDiagramGenerator:
    """
    Generates UML Class Diagrams for Aegis Quantum AI architecture.
    """

    def get_plantuml_code(self) -> str:
        """Returns PlantUML syntax for the system class diagram."""
        return """
@startuml Class_Diagram
skinparam classAttributeIconSize 0
skinparam backgroundColor #FFFFFF
skinparam class {
    BackgroundColor #E6F2FF
    BorderColor #1F77B4
    ArrowColor #333333
}

package "app.ai.model" {
    class AegisQuantumAI {
        +config: AegisModelConfig
        +classical_branch: nn.Module
        +quantum_branch: nn.Module
        +fusion_layer: ResidualHybridFusion
        +classifier: IntelligentThreatClassifier
        +forward(x: Tensor): Tensor
        +parameter_count(): int
    }

    class FeatureEmbedding {
        +input_dim: int
        +embed_dim: int
        +forward(x: Tensor): Tensor
    }

    class TransformerEncoder {
        +num_layers: int
        +num_heads: int
        +forward(x: Tensor): Tensor
    }

    class AdaptiveFeatureCompression {
        +compressed_dim: int
        +forward(x: Tensor): Tensor
    }

    class QuantumFeatureEncoder {
        +num_qubits: int
        +forward(x: Tensor): Tensor
    }

    class VariationalQuantumCircuit {
        +n_qubits: int
        +n_layers: int
        +weights: Parameter
        +forward(x: Tensor): Tensor
    }

    class ResidualHybridFusion {
        +fusion_dim: int
        +forward(classical: Tensor, quantum: Tensor): Tensor
    }

    class ThreatAttentionRefinement {
        +heads: int
        +forward(x: Tensor): Tensor
    }

    class IntelligentThreatClassifier {
        +num_classes: int
        +forward(x: Tensor): Tensor
    }
}

package "app.training" {
    class AegisTrainer {
        +model: AegisQuantumAI
        +config: TrainingConfig
        +fit(): Dict
        +train_epoch(epoch: int): Dict
        +validate(epoch: int): Dict
    }
}

package "app.benchmark" {
    class BenchmarkRunner {
        +model: nn.Module
        +run_all(): BenchmarkResult
    }
}

package "app.explainability" {
    class AegisExplainer {
        +model: nn.Module
        +explain(x: Tensor): Dict
    }
}

package "app.pipeline" {
    class ResearchPipeline {
        +config: PipelineConfig
        +run(workflow: str): PipelineResult
    }
}

AegisQuantumAI *-- FeatureEmbedding
AegisQuantumAI *-- TransformerEncoder
AegisQuantumAI *-- AdaptiveFeatureCompression
AegisQuantumAI *-- QuantumFeatureEncoder
QuantumFeatureEncoder *-- VariationalQuantumCircuit
AegisQuantumAI *-- ResidualHybridFusion
ResidualHybridFusion *-- ThreatAttentionRefinement
AegisQuantumAI *-- IntelligentThreatClassifier

AegisTrainer o-- AegisQuantumAI
BenchmarkRunner o-- AegisQuantumAI
AegisExplainer o-- AegisQuantumAI
ResearchPipeline --> AegisTrainer
ResearchPipeline --> BenchmarkRunner
ResearchPipeline --> AegisExplainer

@enduml
"""

    def get_mermaid_code(self) -> str:
        """Returns Mermaid syntax for the system class diagram."""
        return """
classDiagram
    class AegisQuantumAI {
        +AegisModelConfig config
        +forward(x) Tensor
        +parameter_count() int
    }
    class FeatureEmbedding {
        +forward(x) Tensor
    }
    class TransformerEncoder {
        +forward(x) Tensor
    }
    class QuantumFeatureEncoder {
        +forward(x) Tensor
    }
    class VariationalQuantumCircuit {
        +forward(x) Tensor
    }
    class ResidualHybridFusion {
        +forward(c, q) Tensor
    }
    class IntelligentThreatClassifier {
        +forward(x) Tensor
    }
    class AegisTrainer {
        +fit() Dict
    }
    class BenchmarkRunner {
        +run_all() BenchmarkResult
    }
    class AegisExplainer {
        +explain(x) Dict
    }
    class ResearchPipeline {
        +run(workflow) PipelineResult
    }

    AegisQuantumAI *-- FeatureEmbedding
    AegisQuantumAI *-- TransformerEncoder
    AegisQuantumAI *-- QuantumFeatureEncoder
    QuantumFeatureEncoder *-- VariationalQuantumCircuit
    AegisQuantumAI *-- ResidualHybridFusion
    AegisQuantumAI *-- IntelligentThreatClassifier

    AegisTrainer o-- AegisQuantumAI
    BenchmarkRunner o-- AegisQuantumAI
    AegisExplainer o-- AegisQuantumAI
    ResearchPipeline --> AegisTrainer
"""

    def generate_diagram_figure(self) -> plt.Figure:
        """Generates a high-quality matplotlib vector box diagram."""
        fig, ax = plt.subplots(figsize=(8.0, 6.0))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")

        boxes = [
            (3.8, 6.2, 2.4, 1.2, "AegisQuantumAI\n(Master Model)", "#e6f2ff", "#1f77b4"),
            (0.5, 4.2, 1.8, 1.0, "FeatureEmbedding\n& Transformer", "#ffffff", "#1f77b4"),
            (2.6, 4.2, 1.8, 1.0, "AdaptiveFeature\nCompression", "#ffffff", "#1f77b4"),
            (4.7, 4.2, 2.0, 1.0, "QuantumEncoder\n& PQC Circuit", "#fce8e6", "#d62728"),
            (7.0, 4.2, 2.2, 1.0, "ResidualHybrid\nFusion + Attention", "#e6f4ea", "#2ca02c"),
            (3.8, 2.4, 2.4, 1.0, "IntelligentThreat\nClassifier", "#fef7e0", "#ff7f0e"),
            (0.5, 0.5, 2.0, 1.0, "AegisTrainer\n(Training Engine)", "#ffffff", "#333333"),
            (2.8, 0.5, 2.0, 1.0, "BenchmarkRunner\n(Profiling)", "#ffffff", "#333333"),
            (5.1, 0.5, 2.0, 1.0, "AegisExplainer\n(XAI Framework)", "#ffffff", "#333333"),
            (7.4, 0.5, 2.1, 1.0, "ResearchPipeline\n(Automation)", "#ffffff", "#333333"),
        ]

        for x, y, w, h, text, fc, ec in boxes:
            box = patches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                linewidth=1.2, facecolor=fc, edgecolor=ec, zorder=2
            )
            ax.add_patch(box)
            ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=8, fontweight="bold", zorder=3)

        # Connection lines
        ax.plot([5.0, 5.0], [6.2, 5.2], "k-", lw=1.0, zorder=1)
        ax.plot([1.4, 8.1], [5.2, 5.2], "k-", lw=1.0, zorder=1)
        ax.plot([1.4, 1.4], [5.2, 5.2], "k-", lw=1.0, zorder=1)
        ax.plot([3.5, 3.5], [5.2, 5.2], "k-", lw=1.0, zorder=1)
        ax.plot([5.7, 5.7], [5.2, 5.2], "k-", lw=1.0, zorder=1)
        ax.plot([8.1, 8.1], [5.2, 5.2], "k-", lw=1.0, zorder=1)
        ax.plot([5.0, 5.0], [4.2, 3.4], "k-", lw=1.0, zorder=1)

        ax.set_title("Aegis Quantum AI: UML Class Diagram Architecture", fontsize=10, fontweight="bold", pad=10)
        plt.tight_layout()
        return fig

    def generate(self) -> Tuple[str, str, plt.Figure, UMLMetadata]:
        """Generates all diagram formats and metadata."""
        puml = self.get_plantuml_code()
        mmd = self.get_mermaid_code()
        fig = self.generate_diagram_figure()
        meta = UMLMetadata(
            diagram_id="Class_Diagram",
            diagram_type="class",
            title="System Class Architecture",
            caption=build_uml_caption("Class_Diagram", "System Class Architecture", "UML Class diagram defining all classical, quantum, fusion, trainer, and pipeline classes."),
            tags=["class", "architecture", "uml"],
        )
        return puml, mmd, fig, meta
