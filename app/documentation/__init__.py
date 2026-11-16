"""
Aegis Quantum AI — UML Architecture & Software Engineering Documentation (Task 6.2).

Public API surface for the documentation package.
"""

from app.documentation.documentation_utils import (
    UMLMetadata,
    build_uml_caption,
    ensure_doc_dir,
    save_uml_index,
)
from app.documentation.diagram_exporter import DiagramExporter
from app.documentation.class_diagram import ClassDiagramGenerator
from app.documentation.sequence_diagram import SequenceDiagramGenerator
from app.documentation.activity_diagram import ActivityDiagramGenerator
from app.documentation.component_diagram import ComponentDiagramGenerator
from app.documentation.deployment_diagram import DeploymentDiagramGenerator
from app.documentation.package_diagram import PackageDiagramGenerator
from app.documentation.state_diagram import StateDiagramGenerator
from app.documentation.uml_generator import UMLDiagramGenerator

__all__ = [
    "UMLDiagramGenerator",
    "ClassDiagramGenerator",
    "SequenceDiagramGenerator",
    "ActivityDiagramGenerator",
    "ComponentDiagramGenerator",
    "DeploymentDiagramGenerator",
    "PackageDiagramGenerator",
    "StateDiagramGenerator",
    "DiagramExporter",
    "UMLMetadata",
    "build_uml_caption",
    "ensure_doc_dir",
    "save_uml_index",
]
