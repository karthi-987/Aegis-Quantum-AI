"""
Comprehensive Unit & Integration Tests for Task 6.1
— IEEE Publication Figure Generator Framework.
"""

import json
import os
import shutil
import pytest
import matplotlib.pyplot as plt
import numpy as np

from app.publication import (
    PublicationFigureGenerator,
    ArchitectureDiagramGenerator,
    PipelineVisualizer,
    TrainingVisualizer,
    EvaluationVisualizer,
    BenchmarkVisualizer,
    ExplainabilityVisualizer,
    apply_ieee_style,
    export_figure,
    FigureMetadata,
    IEEEStyleConfig,
    IEEE_COLORS,
    save_metadata_index,
)


@pytest.fixture
def tmp_output_dir(tmp_path):
    d = str(tmp_path / "pub_figures")
    os.makedirs(d, exist_ok=True)
    return d


class TestPublicationUtils:
    """Tests for publication_utils."""

    def test_apply_ieee_style_defaults(self):
        cfg = apply_ieee_style()
        assert cfg.dpi == 300
        assert plt.rcParams["font.family"] == ["serif"]

    def test_export_figure_formats(self, tmp_output_dir):
        fig, ax = plt.subplots()
        ax.plot([1, 2], [3, 4])
        paths = export_figure(fig, tmp_output_dir, "test_fig", formats=["png", "svg", "pdf"])
        plt.close(fig)

        assert os.path.exists(paths["png"])
        assert os.path.exists(paths["svg"])
        assert os.path.exists(paths["pdf"])

    def test_figure_metadata_to_dict(self):
        meta = FigureMetadata(figure_id="fig1", figure_number=1, title="Title")
        d = meta.to_dict()
        assert d["figure_id"] == "fig1"
        assert d["figure_number"] == 1

    def test_save_metadata_index(self, tmp_output_dir):
        meta = FigureMetadata(figure_id="fig1", figure_number=1, title="Title")
        idx_path = save_metadata_index([meta], tmp_output_dir)
        assert os.path.exists(idx_path)
        with open(idx_path) as f:
            data = json.load(f)
        assert data["total_figures"] == 1


class TestVisualizerModules:
    """Tests for individual visualizers."""

    def test_architecture_diagram_generator(self, tmp_output_dir):
        gen = ArchitectureDiagramGenerator()
        fig, meta = gen.generate_system_architecture(output_dir=tmp_output_dir, dpi=100)
        plt.close(fig)
        assert meta.figure_id == "Figure_1_System_Architecture"
        assert os.path.exists(os.path.join(tmp_output_dir, "Figure_1_System_Architecture.png"))

    def test_pipeline_visualizer_training(self, tmp_output_dir):
        vis = PipelineVisualizer()
        fig, meta = vis.generate_training_pipeline_figure(output_dir=tmp_output_dir, dpi=100)
        plt.close(fig)
        assert meta.figure_number == 2

    def test_pipeline_visualizer_quantum(self, tmp_output_dir):
        vis = PipelineVisualizer()
        fig, meta = vis.generate_quantum_pipeline_figure(output_dir=tmp_output_dir, dpi=100)
        plt.close(fig)
        assert meta.figure_number == 3

    def test_training_visualizer(self, tmp_output_dir):
        vis = TrainingVisualizer()
        fig, meta = vis.generate_training_curves_figure(output_dir=tmp_output_dir, dpi=100)
        plt.close(fig)
        assert meta.figure_number == 4

    def test_evaluation_visualizer(self, tmp_output_dir):
        vis = EvaluationVisualizer()
        fig, meta = vis.generate_evaluation_figure(output_dir=tmp_output_dir, dpi=100)
        plt.close(fig)
        assert meta.figure_number == 5

    def test_benchmark_visualizer(self, tmp_output_dir):
        vis = BenchmarkVisualizer()
        fig, meta = vis.generate_benchmark_figure(output_dir=tmp_output_dir, dpi=100)
        plt.close(fig)
        assert meta.figure_number == 6

    def test_explainability_visualizer(self, tmp_output_dir):
        vis = ExplainabilityVisualizer()
        fig, meta = vis.generate_xai_figure(output_dir=tmp_output_dir, dpi=100)
        plt.close(fig)
        assert meta.figure_number == 7


class TestMasterFigureGenerator:
    """End-to-end integration tests for master PublicationFigureGenerator."""

    def test_generate_all_figures(self, tmp_output_dir):
        generator = PublicationFigureGenerator(output_dir=tmp_output_dir, dpi=100)
        results = generator.generate_all_figures()

        assert len(results) == 8
        for i in range(1, 9):
            fig_key = [k for k in results if f"Figure_{i}_" in k][0]
            for fmt in ["png", "svg", "pdf"]:
                assert os.path.exists(results[fig_key].file_paths[fmt])

        assert os.path.exists(os.path.join(tmp_output_dir, "figure_index.json"))
