"""
Aegis Quantum AI — IEEE Publication Toolkit (Tasks 6.1, 6.6 & 8.2).

Public API surface for the publication framework package.
"""

from app.publication.publication_utils import (
    apply_ieee_style,
    export_figure,
    FigureMetadata,
    IEEEStyleConfig,
    IEEE_COLORS,
    IEEE_FIGURE_SIZES,
    IEEE_DPI,
    build_caption,
    add_figure_label,
    save_metadata_index,
    escape_latex,
    format_number,
    format_table_latex,
    format_table_markdown,
    format_table_html,
    format_reference_ieee,
    serialize_publication_data,
)

from app.publication.figure_generator import PublicationFigureGenerator
from app.publication.architecture_diagrams import ArchitectureDiagramGenerator
from app.publication.pipeline_visualizer import PipelineVisualizer
from app.publication.training_visualizer import TrainingVisualizer
from app.publication.evaluation_visualizer import EvaluationVisualizer
from app.publication.benchmark_visualizer import BenchmarkVisualizer
from app.publication.xai_visualizer import ExplainabilityVisualizer

from app.publication.publication_manager import PublicationManager
from app.publication.ieee_table_generator import IEEETableGenerator
from app.publication.ieee_figure_generator import IEEEFigureGenerator
from app.publication.latex_generator import LatexGenerator
from app.publication.manuscript_generator import ManuscriptGenerator
from app.publication.citation_manager import CitationManager, CitationRecord
from app.publication.experiment_summary import ExperimentSummaryGenerator
from app.publication.publication_validator import PublicationValidator

# Task 8.2 — Full Paper & Thesis Generation
from app.publication.paper_generator import PaperGenerator
from app.publication.thesis_generator import ThesisGenerator
from app.publication.figure_manager import FigureManager
from app.publication.table_generator import TableGenerator
from app.publication.bibliography_manager import BibliographyManager

__all__ = [
    # Task 6.1 Figure Generator API
    "PublicationFigureGenerator",
    "ArchitectureDiagramGenerator",
    "PipelineVisualizer",
    "TrainingVisualizer",
    "EvaluationVisualizer",
    "BenchmarkVisualizer",
    "ExplainabilityVisualizer",
    "apply_ieee_style",
    "export_figure",
    "FigureMetadata",
    "IEEEStyleConfig",
    "IEEE_COLORS",
    "IEEE_FIGURE_SIZES",
    "IEEE_DPI",
    "build_caption",
    "add_figure_label",
    "save_metadata_index",
    # Task 6.6 Publication Toolkit API
    "PublicationManager",
    "IEEETableGenerator",
    "IEEEFigureGenerator",
    "LatexGenerator",
    "ManuscriptGenerator",
    "CitationManager",
    "CitationRecord",
    "ExperimentSummaryGenerator",
    "PublicationValidator",
    "escape_latex",
    "format_number",
    "format_table_latex",
    "format_table_markdown",
    "format_table_html",
    "format_reference_ieee",
    "serialize_publication_data",
    # Task 8.2
    "PaperGenerator",
    "ThesisGenerator",
    "FigureManager",
    "TableGenerator",
    "BibliographyManager",
]
