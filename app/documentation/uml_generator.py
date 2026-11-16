"""
UML Generator Master Orchestrator for Aegis Quantum AI (Task 6.2).

Orchestrates generation and multi-format export of all 9 UML architecture diagrams:
- Class_Diagram
- Sequence_Training
- Sequence_Inference
- Activity_Training
- Activity_Inference
- Component_Diagram
- Deployment_Diagram
- Package_Diagram
- State_Diagram
"""

import os
from typing import Dict, Any, Optional, List
import matplotlib.pyplot as plt

from app.documentation.documentation_utils import (
    UMLMetadata,
    save_uml_index,
    ensure_doc_dir,
)
from app.documentation.diagram_exporter import DiagramExporter
from app.documentation.class_diagram import ClassDiagramGenerator
from app.documentation.sequence_diagram import SequenceDiagramGenerator
from app.documentation.activity_diagram import ActivityDiagramGenerator
from app.documentation.component_diagram import ComponentDiagramGenerator
from app.documentation.deployment_diagram import DeploymentDiagramGenerator
from app.documentation.package_diagram import PackageDiagramGenerator
from app.documentation.state_diagram import StateDiagramGenerator
from app.core.logging import logger


class UMLDiagramGenerator:
    """
    Master UML Architecture & Software Engineering Diagram Generator.

    Generates PlantUML, Mermaid, SVG, PNG, and PDF documentation diagrams.
    """

    def __init__(self, output_dir: str = "docs/uml", dpi: int = 300) -> None:
        self.output_dir = ensure_doc_dir(output_dir)
        self.exporter = DiagramExporter(output_dir=self.output_dir, dpi=dpi)

        # Generators
        self.class_gen = ClassDiagramGenerator()
        self.seq_gen = SequenceDiagramGenerator()
        self.act_gen = ActivityDiagramGenerator()
        self.comp_gen = ComponentDiagramGenerator()
        self.deploy_gen = DeploymentDiagramGenerator()
        self.pkg_gen = PackageDiagramGenerator()
        self.state_gen = StateDiagramGenerator()

    def generate_all_diagrams(self) -> Dict[str, UMLMetadata]:
        """
        Generates and exports all 9 UML architecture diagrams into docs/uml/.
        """
        logger.info(f"[UMLDiagramGenerator] Generating all 9 UML architecture diagrams -> '{self.output_dir}'")
        results: Dict[str, UMLMetadata] = {}

        # 1. Class Diagram
        puml, mmd, fig, meta = self.class_gen.generate()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        # 2. Sequence Training
        puml, mmd, fig, meta = self.seq_gen.generate_training()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        # 3. Sequence Inference
        puml, mmd, fig, meta = self.seq_gen.generate_inference()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        # 4. Activity Training
        puml, mmd, fig, meta = self.act_gen.generate_training()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        # 5. Activity Inference
        puml, mmd, fig, meta = self.act_gen.generate_inference()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        # 6. Component Diagram
        puml, mmd, fig, meta = self.comp_gen.generate()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        # 7. Deployment Diagram
        puml, mmd, fig, meta = self.deploy_gen.generate()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        # 8. Package Diagram
        puml, mmd, fig, meta = self.pkg_gen.generate()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        # 9. State Diagram
        puml, mmd, fig, meta = self.state_gen.generate()
        self.exporter.export_all(meta.diagram_id, puml, mmd, fig, meta)
        plt.close(fig)
        results[meta.diagram_id] = meta

        save_uml_index(list(results.values()), self.output_dir)
        logger.info(f"[UMLDiagramGenerator] Successfully generated all 9 UML diagrams with all 5 formats.")
        return results
