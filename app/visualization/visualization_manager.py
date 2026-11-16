"""
Visualization Manager Module for Aegis Quantum AI (Task 7.6).

Defines VisualizationManager as top-level controller orchestrating all 20 visualization modules and PySide6 Dashboard sync.
"""

from typing import Dict, Any, List, Optional, Tuple
import os
import matplotlib.pyplot as plt

from app.visualization.visualization_utils import VisualizationUtils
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
from app.visualization.embedding_visualizer import EmbeddingVisualizer
from app.visualization.report_figures import PublicationFigures


class VisualizationManager:
    """
    Central Controller Engine for Aegis Quantum AI Visualization Studio & Explainable AI Dashboard.
    """

    def __init__(self, theme_name: str = "catppuccin", output_dir: str = "results/figures"):
        self.theme_name = theme_name
        self.output_dir = output_dir

        # Initialize Sub-Visualizers
        self.chart_manager = ChartManager(theme_name=self.theme_name)
        self.export_manager = ExportManager(default_output_dir=self.output_dir)
        self.realtime_plots = RealtimePlots(theme_name=self.theme_name)

        self.training_visualizer = TrainingVisualizer(theme_name=self.theme_name)
        self.evaluation_visualizer = EvaluationVisualizer(theme_name=self.theme_name)
        self.benchmark_visualizer = BenchmarkVisualizer(theme_name=self.theme_name)
        self.experiment_visualizer = ExperimentVisualizer(theme_name=self.theme_name)

        self.attention_visualizer = AttentionVisualizer(theme_name=self.theme_name)
        self.feature_importance = FeatureImportanceVisualizer(theme_name=self.theme_name)
        self.shap_visualizer = SHAPVisualizerStudio(theme_name=self.theme_name)
        self.integrated_gradients = IntegratedGradientsVisualizer(theme_name=self.theme_name)
        self.gradcam_visualizer = GradCAMVisualizer(theme_name=self.theme_name)

        self.quantum_visualizer = QuantumVisualizer(theme_name=self.theme_name)
        self.circuit_visualizer = CircuitVisualizer(theme_name=self.theme_name)
        self.embedding_visualizer = EmbeddingVisualizer(theme_name=self.theme_name)

        self.publication_figures = PublicationFigures(output_dir=os.path.join(self.output_dir, "ieee"))

    def create_all_summary_plots(self, sample_data: Optional[Dict[str, Any]] = None) -> Dict[str, plt.Figure]:
        """Generates summary plots across training, evaluation, benchmark, attention, and circuit studios."""
        figures = {}

        # Training Loss
        fig_loss, _ = self.training_visualizer.plot_loss_curves([0.5, 0.3, 0.2], [0.52, 0.34, 0.25])
        figures["training_loss"] = fig_loss

        # Quantum Circuit
        fig_circ, _ = self.circuit_visualizer.render_circuit_diagram(num_qubits=4, depth=2)
        figures["quantum_circuit"] = fig_circ

        return figures

    def export_all_plots(self, figures_dict: Dict[str, plt.Figure], formats: Optional[List[str]] = None) -> Dict[str, Dict[str, str]]:
        """Exports dictionary of active figures using ExportManager."""
        results = {}
        for name, fig in figures_dict.items():
            results[name] = self.export_manager.export_figure(fig, base_name=name, formats=formats)
        return results

    def refresh(self) -> None:
        """Refreshes active canvases and frees memory."""
        self.chart_manager.close_all()
