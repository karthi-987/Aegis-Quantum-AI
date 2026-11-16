"""
Figure Generator Master Orchestrator for Aegis Quantum AI (Task 6.1).

Master generator orchestrates the generation of all 8 publication figures:
- Figure 1: System Architecture
- Figure 2: Training Pipeline
- Figure 3: Quantum Pipeline
- Figure 4: Training Curves
- Figure 5: Evaluation
- Figure 6: Benchmark
- Figure 7: Explainability
- Figure 8: Research Pipeline Lifecycle
"""

import os
from typing import Dict, Any, Optional, List, Tuple
import matplotlib.pyplot as plt

from app.publication.publication_utils import (
    apply_ieee_style,
    export_figure,
    FigureMetadata,
    IEEEStyleConfig,
    save_metadata_index,
    build_caption,
    add_figure_label,
    IEEE_COLORS,
)
from app.publication.architecture_diagrams import ArchitectureDiagramGenerator
from app.publication.pipeline_visualizer import PipelineVisualizer
from app.publication.training_visualizer import TrainingVisualizer
from app.publication.evaluation_visualizer import EvaluationVisualizer
from app.publication.benchmark_visualizer import BenchmarkVisualizer
from app.publication.xai_visualizer import ExplainabilityVisualizer
from app.core.logging import logger


class PublicationFigureGenerator:
    """
    Master Publication Figure Generator for Aegis Quantum AI.

    Generates IEEE journal-quality figures in PNG, SVG, and PDF formats.
    """

    def __init__(
        self,
        output_dir: str = "publication_figures",
        dpi: int = 300,
        formats: Optional[List[str]] = None,
        style_config: Optional[IEEEStyleConfig] = None,
    ) -> None:
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.dpi = dpi
        self.formats = formats or ["png", "svg", "pdf"]
        self.style_config = apply_ieee_style(style_config or IEEEStyleConfig(dpi=self.dpi, output_dir=self.output_dir))

        # Sub-visualizers
        self.arch_gen = ArchitectureDiagramGenerator(self.style_config)
        self.pipeline_vis = PipelineVisualizer(self.style_config)
        self.training_vis = TrainingVisualizer(self.style_config)
        self.eval_vis = EvaluationVisualizer(self.style_config)
        self.bench_vis = BenchmarkVisualizer(self.style_config)
        self.xai_vis = ExplainabilityVisualizer(self.style_config)

    def generate_research_pipeline_figure(
        self,
        figure_id: str = "Figure_8_Research_Pipeline",
    ) -> Tuple[plt.Figure, FigureMetadata]:
        """
        Generates Figure 8: Research Pipeline Lifecycle (Task 5.8 integration).
        """
        fig, ax = plt.subplots(figsize=(7.16, 3.8))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")

        stages = [
            ("Dataset", "Schema & Loaders", IEEE_COLORS["blue"]),
            ("Training", "Hybrid Fit Loop", IEEE_COLORS["cyan"]),
            ("Evaluation", "ROC & Confusion", IEEE_COLORS["green"]),
            ("XAI", "SHAP & LIME", IEEE_COLORS["purple"]),
            ("Benchmark", "Latency & Memory", IEEE_COLORS["orange"]),
            ("Report", "PDF/HTML Export", IEEE_COLORS["red"]),
        ]

        w, h = 1.3, 2.0
        y = 1.0

        for i, (name, sub, col) in enumerate(stages):
            x = 0.2 + i * 1.6
            self.arch_gen.draw_rounded_box(ax, (x, y), w, h, name, facecolor="#ffffff", edgecolor=col, subtext=sub)

            if i < len(stages) - 1:
                self.arch_gen.draw_arrow(ax, (x + w, y + h / 2.0), (x + w + 0.3, y + h / 2.0))

        ax.set_title("Aegis Quantum AI: Research Pipeline Lifecycle (Task 5.8 Integration)", fontsize=10, fontweight="bold", pad=12)

        meta = FigureMetadata(
            figure_id=figure_id,
            figure_number=8,
            title="Research Pipeline Lifecycle",
            caption=build_caption(8, "Research Pipeline Lifecycle", "Unified automation pipeline stages orchestrating dataset loading, hybrid model training, evaluation, XAI, benchmarking, and manuscript report generation."),
            width_in=7.16,
            height_in=3.8,
            dpi=self.dpi,
            tags=["research_pipeline", "automation", "lifecycle"],
        )

        export_figure(fig, self.output_dir, figure_id, formats=self.formats, dpi=self.dpi, metadata=meta)
        plt.close(fig)
        return fig, meta

    def generate_all_figures(self) -> Dict[str, FigureMetadata]:
        """
        Generates all 8 publication figures and persits metadata index.
        """
        logger.info(f"[PublicationFigureGenerator] Generating all 8 IEEE publication figures -> '{self.output_dir}'")
        results: Dict[str, FigureMetadata] = {}

        # Fig 1
        _, m1 = self.arch_gen.generate_system_architecture(self.output_dir, dpi=self.dpi)
        results[m1.figure_id] = m1

        # Fig 2
        _, m2 = self.pipeline_vis.generate_training_pipeline_figure(self.output_dir, dpi=self.dpi)
        results[m2.figure_id] = m2

        # Fig 3
        _, m3 = self.pipeline_vis.generate_quantum_pipeline_figure(self.output_dir, dpi=self.dpi)
        results[m3.figure_id] = m3

        # Fig 4
        _, m4 = self.training_vis.generate_training_curves_figure(output_dir=self.output_dir, dpi=self.dpi)
        results[m4.figure_id] = m4

        # Fig 5
        _, m5 = self.eval_vis.generate_evaluation_figure(output_dir=self.output_dir, dpi=self.dpi)
        results[m5.figure_id] = m5

        # Fig 6
        _, m6 = self.bench_vis.generate_benchmark_figure(output_dir=self.output_dir, dpi=self.dpi)
        results[m6.figure_id] = m6

        # Fig 7
        _, m7 = self.xai_vis.generate_xai_figure(output_dir=self.output_dir, dpi=self.dpi)
        results[m7.figure_id] = m7

        # Fig 8
        _, m8 = self.generate_research_pipeline_figure()
        results[m8.figure_id] = m8

        save_metadata_index(list(results.values()), self.output_dir)
        logger.info(f"[PublicationFigureGenerator] Successfully generated and exported all 8 IEEE publication figures.")
        return results
