"""
Comprehensive Unit & Integration Tests for Task 6.2
— UML Architecture & Software Engineering Diagram Generator Framework.
"""

import json
import os
import pytest
import matplotlib.pyplot as plt

from app.documentation import (
    UMLDiagramGenerator,
    ClassDiagramGenerator,
    SequenceDiagramGenerator,
    ActivityDiagramGenerator,
    ComponentDiagramGenerator,
    DeploymentDiagramGenerator,
    PackageDiagramGenerator,
    StateDiagramGenerator,
    DiagramExporter,
    UMLMetadata,
    save_uml_index,
)


@pytest.fixture
def tmp_uml_dir(tmp_path):
    d = str(tmp_path / "docs_uml")
    os.makedirs(d, exist_ok=True)
    return d


class TestDocumentationUtils:
    """Tests for documentation_utils."""

    def test_uml_metadata_dict(self):
        meta = UMLMetadata(diagram_id="class1", diagram_type="class", title="Class Diagram")
        d = meta.to_dict()
        assert d["diagram_id"] == "class1"
        assert d["diagram_type"] == "class"

    def test_save_uml_index(self, tmp_uml_dir):
        meta = UMLMetadata(diagram_id="class1", diagram_type="class", title="Class Diagram")
        idx_path = save_uml_index([meta], tmp_uml_dir)
        assert os.path.exists(idx_path)
        with open(idx_path) as f:
            data = json.load(f)
        assert data["total_diagrams"] == 1


class TestDiagramExporter:
    """Tests for DiagramExporter."""

    def test_export_all_formats(self, tmp_uml_dir):
        exporter = DiagramExporter(output_dir=tmp_uml_dir, dpi=100)
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])

        meta = UMLMetadata(diagram_id="test_diag", diagram_type="class")
        paths = exporter.export_all("test_diag", "@startuml\n@enduml", "flowchart TD", fig, meta)
        plt.close(fig)

        for fmt in ["puml", "mmd", "svg", "png", "pdf"]:
            assert fmt in paths
            assert os.path.exists(paths[fmt])


class TestIndividualUMLGenerators:
    """Tests for individual UML generators."""

    def test_class_diagram_generator(self):
        gen = ClassDiagramGenerator()
        puml, mmd, fig, meta = gen.generate()
        plt.close(fig)
        assert "@startuml" in puml
        assert "classDiagram" in mmd
        assert meta.diagram_id == "Class_Diagram"

    def test_sequence_diagram_generator(self):
        gen = SequenceDiagramGenerator()
        puml_t, mmd_t, fig_t, meta_t = gen.generate_training()
        plt.close(fig_t)
        assert meta_t.diagram_id == "Sequence_Training"

        puml_i, mmd_i, fig_i, meta_i = gen.generate_inference()
        plt.close(fig_i)
        assert meta_i.diagram_id == "Sequence_Inference"

    def test_activity_diagram_generator(self):
        gen = ActivityDiagramGenerator()
        puml_t, mmd_t, fig_t, meta_t = gen.generate_training()
        plt.close(fig_t)
        assert meta_t.diagram_id == "Activity_Training"

        puml_i, mmd_i, fig_i, meta_i = gen.generate_inference()
        plt.close(fig_i)
        assert meta_i.diagram_id == "Activity_Inference"

    def test_component_diagram_generator(self):
        gen = ComponentDiagramGenerator()
        puml, mmd, fig, meta = gen.generate()
        plt.close(fig)
        assert meta.diagram_id == "Component_Diagram"

    def test_deployment_diagram_generator(self):
        gen = DeploymentDiagramGenerator()
        puml, mmd, fig, meta = gen.generate()
        plt.close(fig)
        assert meta.diagram_id == "Deployment_Diagram"

    def test_package_diagram_generator(self):
        gen = PackageDiagramGenerator()
        puml, mmd, fig, meta = gen.generate()
        plt.close(fig)
        assert meta.diagram_id == "Package_Diagram"

    def test_state_diagram_generator(self):
        gen = StateDiagramGenerator()
        puml, mmd, fig, meta = gen.generate()
        plt.close(fig)
        assert meta.diagram_id == "State_Diagram"


class TestMasterUMLDiagramGenerator:
    """End-to-end integration tests for UMLDiagramGenerator."""

    def test_generate_all_diagrams(self, tmp_uml_dir):
        master = UMLDiagramGenerator(output_dir=tmp_uml_dir, dpi=100)
        results = master.generate_all_diagrams()

        assert len(results) == 9
        expected_ids = [
            "Class_Diagram",
            "Sequence_Training",
            "Sequence_Inference",
            "Activity_Training",
            "Activity_Inference",
            "Component_Diagram",
            "Deployment_Diagram",
            "Package_Diagram",
            "State_Diagram",
        ]

        for d_id in expected_ids:
            assert d_id in results
            meta = results[d_id]
            for fmt in ["puml", "mmd", "svg", "png", "pdf"]:
                assert fmt in meta.file_paths
                assert os.path.exists(meta.file_paths[fmt])

        assert os.path.exists(os.path.join(tmp_uml_dir, "uml_index.json"))
