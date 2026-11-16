"""
Aegis Quantum AI — Advanced Visualization Studio & Explainable AI Dashboard (Task 6.2 + 7.6).

Public API surface for the visualization package.
"""

from app.visualization.visualization_utils import (
    apply_theme,
    export_visualization,
    safe_json_serialize,
    VisualizationConfig,
    AEGIS_PALETTES,
    VisualizationUtils,
)

from app.visualization.visualization_manager import VisualizationManager
from app.visualization.chart_manager import ChartManager
from app.visualization.export_manager import ExportManager
from app.visualization.realtime_plots import RealtimePlots
from app.visualization.training_visualizer import TrainingVisualizer
from app.visualization.evaluation_visualizer import EvaluationVisualizer
from app.visualization.benchmark_visualizer import BenchmarkVisualizer
from app.visualization.experiment_visualizer import ExperimentVisualizer
from app.visualization.attention_visualizer import AttentionVisualizer
from app.visualization.feature_importance import FeatureImportanceVisualizer
from app.visualization.shap_visualizer import SHAPVisualizerStudio
from app.visualization.integrated_gradients import IntegratedGradientsVisualizer
from app.visualization.gradcam_visualizer import GradCAMVisualizer
from app.visualization.quantum_visualizer import QuantumVisualizer
from app.visualization.circuit_visualizer import CircuitVisualizer
from app.visualization.dimensionality_reduction import DimensionalityReducer
from app.visualization.embedding_visualizer import EmbeddingVisualizer
from app.visualization.report_figures import PublicationFigures

# Task 6.2 Legacy Aliases
from app.visualization.attention_plots import AttentionPlotter
from app.visualization.fusion_visualizer import FusionVisualizer
from app.visualization.prediction_visualizer import PredictionVisualizer
from app.visualization.dashboard import AegisDashboard

__all__ = [
    "VisualizationManager",
    "ChartManager",
    "ExportManager",
    "RealtimePlots",
    "TrainingVisualizer",
    "EvaluationVisualizer",
    "BenchmarkVisualizer",
    "ExperimentVisualizer",
    "AttentionVisualizer",
    "FeatureImportanceVisualizer",
    "SHAPVisualizerStudio",
    "IntegratedGradientsVisualizer",
    "GradCAMVisualizer",
    "QuantumVisualizer",
    "CircuitVisualizer",
    "DimensionalityReducer",
    "EmbeddingVisualizer",
    "PublicationFigures",
    "VisualizationUtils",
    "apply_theme",
    "export_visualization",
    "safe_json_serialize",
    "VisualizationConfig",
    "AEGIS_PALETTES",
    "AttentionPlotter",
    "FusionVisualizer",
    "PredictionVisualizer",
    "AegisDashboard",
]
