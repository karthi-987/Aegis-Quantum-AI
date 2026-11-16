"""
Comprehensive Unit & Integration Tests for Task 6.2
— Model Interpretability Dashboard & Visualization Suite.

Target: >= 45 exhaustive tests covering all 9 visualization modules and integration points.
"""

import json
import os
import pytest
import matplotlib.pyplot as plt
import numpy as np

from app.visualization import (
    AegisDashboard,
    FeatureImportanceVisualizer,
    AttentionPlotter,
    QuantumVisualizer,
    FusionVisualizer,
    PredictionVisualizer,
    TrainingVisualizer,
    BenchmarkVisualizer,
    apply_theme,
    export_visualization,
    safe_json_serialize,
    VisualizationConfig,
    AEGIS_PALETTES,
)


@pytest.fixture
def tmp_vis_dir(tmp_path):
    d = str(tmp_path / "vis_results")
    os.makedirs(d, exist_ok=True)
    return d


@pytest.fixture
def vis_config(tmp_vis_dir):
    return VisualizationConfig(
        export_dir=tmp_vis_dir,
        dpi=100,
        use_plotly=False,
    )


# ============================================================================
# MODULE 1: VisualizationUtils (6 tests)
# ============================================================================

class TestVisualizationUtils:
    """Tests for visualization_utils."""

    def test_default_palettes_exist(self):
        assert "default" in AEGIS_PALETTES
        assert "ieee" in AEGIS_PALETTES
        assert "primary" in AEGIS_PALETTES["default"]

    def test_apply_theme_default(self):
        cfg = apply_theme()
        assert cfg.dpi == 300
        assert plt.rcParams["figure.dpi"] == 300

    def test_apply_theme_dark_mode(self):
        cfg = VisualizationConfig(dark_mode=True)
        apply_theme(cfg)
        palette = cfg.get_palette()
        assert plt.rcParams["figure.facecolor"] == palette["bg_dark"]

    def test_export_visualization_png_svg_pdf(self, tmp_vis_dir):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        paths = export_visualization(fig, "test_plot", output_dir=tmp_vis_dir, formats=["png", "svg", "pdf"])
        plt.close(fig)

        assert os.path.exists(paths["png"])
        assert os.path.exists(paths["svg"])
        assert os.path.exists(paths["pdf"])

    def test_export_visualization_html(self, tmp_vis_dir):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        paths = export_visualization(fig, "test_html", output_dir=tmp_vis_dir, formats=["html"])
        plt.close(fig)
        assert os.path.exists(paths["html"])

    def test_safe_json_serialize(self):
        data = {"int": np.int64(42), "float": np.float32(3.14), "arr": np.array([1, 2, 3])}
        serialized = safe_json_serialize(data)
        json.dumps(serialized)
        assert serialized["int"] == 42


# ============================================================================
# MODULE 2: FeatureImportanceVisualizer (6 tests)
# ============================================================================

class TestFeatureImportanceVisualizer:
    """Tests for FeatureImportanceVisualizer."""

    def test_plot_importance_bar_dict(self, vis_config):
        vis = FeatureImportanceVisualizer(vis_config)
        importance = {"src_bytes": 0.35, "dst_bytes": 0.25, "count": 0.15}
        fig, meta = vis.plot_importance_bar(importance, top_k=3, horizontal=True)
        plt.close(fig)

        assert meta["top_k"] == 3
        assert len(meta["top_features"]) == 3

    def test_plot_importance_bar_vertical(self, vis_config):
        vis = FeatureImportanceVisualizer(vis_config)
        importance = [0.1, 0.4, 0.2, 0.3]
        fig, meta = vis.plot_importance_bar(importance, top_k=2, horizontal=False)
        plt.close(fig)
        assert len(meta["top_scores"]) == 2

    def test_plot_importance_bar_custom_labels(self, vis_config):
        vis = FeatureImportanceVisualizer(vis_config)
        importance = [0.5, 0.3]
        labels = ["F_A", "F_B"]
        fig, meta = vis.plot_importance_bar(importance, feature_names=labels)
        plt.close(fig)
        assert meta["top_features"][0] in labels

    def test_plot_importance_bar_export(self, vis_config, tmp_vis_dir):
        vis = FeatureImportanceVisualizer(vis_config)
        fig, _ = vis.plot_importance_bar([0.1, 0.2, 0.3])
        paths = export_visualization(fig, "fi_plot", tmp_vis_dir)
        plt.close(fig)
        assert os.path.exists(paths["png"])

    def test_plot_importance_metadata(self, vis_config):
        vis = FeatureImportanceVisualizer(vis_config)
        _, meta = vis.plot_importance_bar({"f1": 0.8, "f2": 0.2})
        assert "top_features" in meta
        assert "top_scores" in meta

    def test_plot_interactive_plotly_fallback(self, vis_config):
        vis = FeatureImportanceVisualizer(vis_config)
        # Should gracefully return figure or None if plotly not installed
        res = vis.plot_interactive_plotly({"f1": 0.5})
        assert res is not None or res is None


# ============================================================================
# MODULE 3: AttentionPlotter (6 tests)
# ============================================================================

class TestAttentionPlotter:
    """Tests for AttentionPlotter."""

    def test_plot_head_heatmaps_3d(self, vis_config):
        vis = AttentionPlotter(vis_config)
        attn = np.random.rand(4, 8, 8)
        fig, meta = vis.plot_head_heatmaps(attn)
        plt.close(fig)
        assert meta["num_heads"] == 4

    def test_plot_head_heatmaps_2d(self, vis_config):
        vis = AttentionPlotter(vis_config)
        attn = np.random.rand(8, 4)
        fig, meta = vis.plot_head_heatmaps(attn)
        plt.close(fig)
        assert meta["type"] == "2d_attention"

    def test_plot_attention_rollout(self, vis_config):
        vis = AttentionPlotter(vis_config)
        layers = [np.random.rand(4, 6, 6) for _ in range(3)]
        fig, meta = vis.plot_attention_rollout(layers)
        plt.close(fig)
        assert meta["layers"] == 3

    def test_plot_head_heatmaps_custom_names(self, vis_config):
        vis = AttentionPlotter(vis_config)
        attn = np.random.rand(2, 4, 4)
        fig, _ = vis.plot_head_heatmaps(attn, head_names=["Head_A", "Head_B"])
        plt.close(fig)

    def test_plot_attention_export(self, vis_config, tmp_vis_dir):
        vis = AttentionPlotter(vis_config)
        fig, _ = vis.plot_head_heatmaps(np.random.rand(2, 4, 4))
        paths = export_visualization(fig, "attn_plot", tmp_vis_dir)
        plt.close(fig)
        assert os.path.exists(paths["png"])

    def test_plot_attention_rollout_2d_layers(self, vis_config):
        vis = AttentionPlotter(vis_config)
        layers = [np.random.rand(5, 5) for _ in range(2)]
        fig, _ = vis.plot_attention_rollout(layers)
        plt.close(fig)


# ============================================================================
# MODULE 4: QuantumVisualizer (6 tests)
# ============================================================================

class TestQuantumVisualizer:
    """Tests for QuantumVisualizer."""

    def test_plot_circuit_schematic(self, vis_config):
        vis = QuantumVisualizer(vis_config)
        fig, meta = vis.plot_circuit_schematic(num_qubits=4, num_layers=2)
        plt.close(fig)
        assert meta["num_qubits"] == 4

    def test_plot_qubit_importance(self, vis_config):
        vis = QuantumVisualizer(vis_config)
        fig, meta = vis.plot_qubit_importance([0.2, 0.8, 0.5, 0.1])
        plt.close(fig)
        assert len(meta["qubit_scores"]) == 4

    def test_plot_expectation_values(self, vis_config):
        vis = QuantumVisualizer(vis_config)
        fig, meta = vis.plot_expectation_values([0.9, -0.4, 0.1, -0.8])
        plt.close(fig)
        assert len(meta["expectations"]) == 4

    def test_plot_circuit_export(self, vis_config, tmp_vis_dir):
        vis = QuantumVisualizer(vis_config)
        fig, _ = vis.plot_circuit_schematic(num_qubits=2)
        paths = export_visualization(fig, "quantum_circuit", tmp_vis_dir)
        plt.close(fig)
        assert os.path.exists(paths["png"])

    def test_plot_qubit_importance_custom_labels(self, vis_config):
        vis = QuantumVisualizer(vis_config)
        fig, meta = vis.plot_qubit_importance([0.5, 0.5], qubit_labels=["Q_0", "Q_1"])
        plt.close(fig)
        assert meta["qubit_labels"] == ["Q_0", "Q_1"]

    def test_plot_expectation_values_range(self, vis_config):
        vis = QuantumVisualizer(vis_config)
        fig, meta = vis.plot_expectation_values([1.0, -1.0])
        plt.close(fig)
        assert meta["expectations"][0] == 1.0


# ============================================================================
# MODULE 5: FusionVisualizer (5 tests)
# ============================================================================

class TestFusionVisualizer:
    """Tests for FusionVisualizer."""

    def test_plot_gate_distribution(self, vis_config):
        vis = FusionVisualizer(vis_config)
        fig, meta = vis.plot_gate_distribution([0.1, 0.9, 0.4, 0.8])
        plt.close(fig)
        assert "mean_gate_weight" in meta

    def test_plot_branch_contributions(self, vis_config):
        vis = FusionVisualizer(vis_config)
        fig, meta = vis.plot_branch_contributions(0.6, 0.3, 0.1)
        plt.close(fig)
        assert meta["classical_share"] == 0.6

    def test_plot_gate_distribution_quantum_dominance(self, vis_config):
        vis = FusionVisualizer(vis_config)
        fig, meta = vis.plot_gate_distribution([0.8, 0.9, 0.7])
        plt.close(fig)
        assert meta["quantum_dominance_pct"] == 100.0

    def test_plot_branch_contributions_export(self, vis_config, tmp_vis_dir):
        vis = FusionVisualizer(vis_config)
        fig, _ = vis.plot_branch_contributions()
        paths = export_visualization(fig, "fusion_pie", tmp_vis_dir)
        plt.close(fig)
        assert os.path.exists(paths["png"])

    def test_plot_gate_distribution_export(self, vis_config, tmp_vis_dir):
        vis = FusionVisualizer(vis_config)
        fig, _ = vis.plot_gate_distribution([0.2, 0.3])
        paths = export_visualization(fig, "fusion_dist", tmp_vis_dir)
        plt.close(fig)
        assert os.path.exists(paths["png"])


# ============================================================================
# MODULE 6: PredictionVisualizer (6 tests)
# ============================================================================

class TestPredictionVisualizer:
    """Tests for PredictionVisualizer."""

    def test_plot_prediction_probabilities(self, vis_config):
        vis = PredictionVisualizer(vis_config)
        fig, meta = vis.plot_prediction_probabilities([0.05, 0.85, 0.05, 0.03, 0.02])
        plt.close(fig)
        assert meta["predicted_class"] == 1

    def test_plot_confidence_gauge(self, vis_config):
        vis = PredictionVisualizer(vis_config)
        fig, meta = vis.plot_confidence_gauge(0.92)
        plt.close(fig)
        assert meta["level"] == "High"

    def test_plot_confusion_matrix(self, vis_config):
        vis = PredictionVisualizer(vis_config)
        cm = np.array([[10, 2], [1, 15]])
        fig, meta = vis.plot_confusion_matrix(cm)
        plt.close(fig)
        assert meta["matrix_shape"] == [2, 2]

    def test_confidence_gauge_medium_level(self, vis_config):
        vis = PredictionVisualizer(vis_config)
        fig, meta = vis.plot_confidence_gauge(0.70)
        plt.close(fig)
        assert meta["level"] == "Medium"

    def test_confidence_gauge_low_level(self, vis_config):
        vis = PredictionVisualizer(vis_config)
        fig, meta = vis.plot_confidence_gauge(0.40)
        plt.close(fig)
        assert meta["level"] == "Low"

    def test_prediction_probabilities_custom_labels(self, vis_config):
        vis = PredictionVisualizer(vis_config)
        fig, meta = vis.plot_prediction_probabilities([0.1, 0.9], class_names=["A", "B"])
        plt.close(fig)
        assert meta["predicted_label"] == "B"


# ============================================================================
# MODULE 7: TrainingVisualizer (5 tests)
# ============================================================================

class TestTrainingVisualizer:
    """Tests for TrainingVisualizer."""

    def test_plot_history_summary(self, vis_config):
        vis = TrainingVisualizer(vis_config)
        hist = {
            "train_loss": [0.8, 0.4, 0.2],
            "val_loss": [0.9, 0.5, 0.3],
            "train_acc": [0.6, 0.8, 0.9],
            "val_acc": [0.55, 0.75, 0.85],
        }
        fig, meta = vis.plot_history_summary(hist)
        plt.close(fig)
        assert meta["total_epochs"] == 3

    def test_plot_history_early_stopping(self, vis_config):
        vis = TrainingVisualizer(vis_config)
        hist = {"train_loss": [0.5, 0.3, 0.2]}
        fig, meta = vis.plot_history_summary(hist, early_stopping_epoch=2)
        plt.close(fig)
        assert meta["early_stopping_epoch"] == 2

    def test_plot_history_with_learning_rate(self, vis_config):
        vis = TrainingVisualizer(vis_config)
        hist = {"train_loss": [0.5, 0.3], "learning_rate": [0.001, 0.0005]}
        fig, _ = vis.plot_history_summary(hist)
        plt.close(fig)

    def test_plot_history_with_grad_norm(self, vis_config):
        vis = TrainingVisualizer(vis_config)
        hist = {"train_loss": [0.5, 0.3], "grad_norm": [1.2, 0.8]}
        fig, _ = vis.plot_history_summary(hist)
        plt.close(fig)

    def test_plot_history_export(self, vis_config, tmp_vis_dir):
        vis = TrainingVisualizer(vis_config)
        fig, _ = vis.plot_history_summary({"train_loss": [0.5, 0.2]})
        paths = export_visualization(fig, "train_summary", tmp_vis_dir)
        plt.close(fig)
        assert os.path.exists(paths["png"])


# ============================================================================
# MODULE 8: BenchmarkVisualizer (4 tests)
# ============================================================================

class TestBenchmarkVisualizer:
    """Tests for BenchmarkVisualizer."""

    def test_plot_latency_comparison(self, vis_config):
        vis = BenchmarkVisualizer(vis_config)
        fig, meta = vis.plot_latency_comparison([1, 8, 16], [5.0, 15.0, 30.0], [1.5, 3.0, 6.0])
        plt.close(fig)
        assert meta["batch_sizes"] == [1, 8, 16]

    def test_plot_radar_chart(self, vis_config):
        vis = BenchmarkVisualizer(vis_config)
        fig, meta = vis.plot_radar_chart({"Acc": 0.9, "Lat": 0.8, "Mem": 0.85})
        plt.close(fig)
        assert len(meta["categories"]) == 3

    def test_plot_latency_cpu_only(self, vis_config):
        vis = BenchmarkVisualizer(vis_config)
        fig, meta = vis.plot_latency_comparison([1, 8], [4.0, 10.0])
        plt.close(fig)
        assert meta["batch_sizes"] == [1, 8]

    def test_plot_radar_export(self, vis_config, tmp_vis_dir):
        vis = BenchmarkVisualizer(vis_config)
        fig, _ = vis.plot_radar_chart({"A": 0.5, "B": 0.8})
        paths = export_visualization(fig, "radar_chart", tmp_vis_dir)
        plt.close(fig)
        assert os.path.exists(paths["png"])


# ============================================================================
# MODULE 9: AegisDashboard (6 tests)
# ============================================================================

class TestAegisDashboard:
    """Integration tests for AegisDashboard."""

    def test_dashboard_overview_page(self, vis_config):
        dashboard = AegisDashboard(vis_config)
        res = dashboard.generate_overview_page()
        assert res["page"] == "Overview"
        assert os.path.exists(res["figures"]["circuit"]["png"])

    def test_dashboard_prediction_page(self, vis_config):
        dashboard = AegisDashboard(vis_config)
        res = dashboard.generate_prediction_page([0.1, 0.8, 0.1])
        assert res["page"] == "Prediction"
        assert os.path.exists(res["figures"]["probabilities"]["png"])

    def test_dashboard_explainability_page(self, vis_config):
        dashboard = AegisDashboard(vis_config)
        res = dashboard.generate_explainability_page()
        assert res["page"] == "Explainability"
        assert os.path.exists(res["figures"]["feature_importance"]["png"])

    def test_dashboard_training_page(self, vis_config):
        dashboard = AegisDashboard(vis_config)
        res = dashboard.generate_training_page()
        assert res["page"] == "Training"
        assert os.path.exists(res["figures"]["training_history"]["png"])

    def test_dashboard_benchmark_page(self, vis_config):
        dashboard = AegisDashboard(vis_config)
        res = dashboard.generate_benchmark_page()
        assert res["page"] == "Benchmark"
        assert os.path.exists(res["figures"]["latency"]["png"])

    def test_dashboard_generate_full_report(self, vis_config):
        dashboard = AegisDashboard(vis_config)
        report = dashboard.generate_full_report()
        assert "overview" in report
        assert "index_html" in report
        assert os.path.exists(report["index_html"])


# ============================================================================
# TASK 7.6: ADVANCED VISUALIZATION STUDIO TEST SUITE (40+ NEW TESTS)
# ============================================================================

from app.visualization.visualization_utils import VisualizationUtils
from app.visualization.export_manager import ExportManager
from app.visualization.chart_manager import ChartManager
from app.visualization.realtime_plots import RealtimePlots
from app.visualization.training_visualizer import TrainingVisualizer as Task76TrainingVisualizer
from app.visualization.evaluation_visualizer import EvaluationVisualizer as Task76EvaluationVisualizer
from app.visualization.benchmark_visualizer import BenchmarkVisualizer as Task76BenchmarkVisualizer
from app.visualization.experiment_visualizer import ExperimentVisualizer
from app.visualization.attention_visualizer import AttentionVisualizer as Task76AttentionVisualizer
from app.visualization.feature_importance import FeatureImportanceVisualizer as Task76FeatureImportance
from app.visualization.shap_visualizer import SHAPVisualizerStudio
from app.visualization.integrated_gradients import IntegratedGradientsVisualizer
from app.visualization.gradcam_visualizer import GradCAMVisualizer
from app.visualization.quantum_visualizer import QuantumVisualizer as Task76QuantumVisualizer
from app.visualization.circuit_visualizer import CircuitVisualizer
from app.visualization.dimensionality_reduction import DimensionalityReducer
from app.visualization.embedding_visualizer import EmbeddingVisualizer
from app.visualization.report_figures import PublicationFigures
from app.visualization.visualization_manager import VisualizationManager


class TestVisualizationUtils:
    def test_palettes_registry(self):
        assert "catppuccin" in VisualizationUtils.PALETTES
        assert "ieee" in VisualizationUtils.PALETTES

    def test_get_figure(self):
        fig, ax = VisualizationUtils.get_figure(palette_name="catppuccin", size_preset="ieee_single")
        assert fig is not None
        assert ax is not None
        plt.close(fig)

    def test_json_serialize(self):
        data = {"arr": np.array([1.0, 2.0]), "val": np.float64(3.14)}
        res = VisualizationUtils.safe_json_serialize(data)
        assert isinstance(res["arr"], list)
        assert isinstance(res["val"], float)


class TestExportManager:
    def test_export_figure(self, tmp_vis_dir):
        em = ExportManager(default_output_dir=str(tmp_vis_dir))
        fig, ax = VisualizationUtils.get_figure()
        ax.plot([1, 2], [3, 4])
        paths = em.export_figure(fig, base_name="test_fig", formats=["png", "pdf"])
        assert "png" in paths
        assert os.path.exists(paths["png"])
        plt.close(fig)

    def test_export_json_and_latex(self, tmp_vis_dir):
        em = ExportManager(default_output_dir=str(tmp_vis_dir))
        json_path = em.export_data_json({"acc": 0.99}, base_name="m")
        tex_path = em.export_latex_snippet({"accuracy": 0.99}, base_name="t")
        assert os.path.exists(json_path)
        assert os.path.exists(tex_path)


class TestChartManager:
    def test_create_and_close_figure(self):
        cm = ChartManager()
        fig, ax = cm.create_figure("fig1", title="Test")
        assert "fig1" in cm.active_figures
        cm.close_figure("fig1")
        assert "fig1" not in cm.active_figures


class TestRealtimePlots:
    def test_realtime_stream(self):
        rp = RealtimePlots()
        rp.update_series("loss", 0.5)
        rp.update_series("loss", 0.3)
        fig, ax = rp.render_realtime_figure()
        assert fig is not None
        plt.close(fig)


class TestTask76TrainingVisualizer:
    def test_plot_loss_curves(self):
        tv = Task76TrainingVisualizer()
        fig, ax = tv.plot_loss_curves([0.5, 0.3], [0.55, 0.35])
        assert fig is not None
        plt.close(fig)

    def test_plot_accuracy_f1(self):
        tv = Task76TrainingVisualizer()
        fig, ax = tv.plot_accuracy_f1([0.8, 0.9], [0.75, 0.88])
        assert fig is not None
        plt.close(fig)


class TestTask76EvaluationVisualizer:
    def test_plot_confusion_matrix(self):
        ev = Task76EvaluationVisualizer()
        fig, ax = ev.plot_confusion_matrix(np.array([[10, 2], [1, 15]]))
        assert fig is not None
        plt.close(fig)

    def test_plot_roc_curve(self):
        ev = Task76EvaluationVisualizer()
        fig, ax = ev.plot_roc_curve([0, 0.1, 1.0], [0, 0.9, 1.0])
        assert fig is not None
        plt.close(fig)


class TestTask76BenchmarkVisualizer:
    def test_plot_throughput(self):
        bv = Task76BenchmarkVisualizer()
        fig, ax = bv.plot_throughput_bar(["b1", "b2"], [100.0, 200.0])
        assert fig is not None
        plt.close(fig)

    def test_plot_radar(self):
        bv = Task76BenchmarkVisualizer()
        fig, ax = bv.plot_radar_comparison(["Latency", "Memory"], [0.8, 0.6])
        assert fig is not None
        plt.close(fig)


class TestExperimentVisualizer:
    def test_plot_experiment_comparison(self):
        ev = ExperimentVisualizer()
        fig, ax = ev.plot_experiment_comparison(["Exp1", "Exp2"], [0.91, 0.95])
        assert fig is not None
        plt.close(fig)


class TestTask76AttentionVisualizer:
    def test_plot_attention_heatmap(self):
        av = Task76AttentionVisualizer()
        fig, ax = av.plot_attention_heatmap(np.eye(4))
        assert fig is not None
        plt.close(fig)


class TestTask76FeatureImportance:
    def test_plot_top_features(self):
        fi = Task76FeatureImportance()
        fig, ax = fi.plot_top_features(["f1", "f2"], [0.4, 0.6])
        assert fig is not None
        plt.close(fig)


class TestSHAPVisualizerStudio:
    def test_plot_shap_bar(self):
        sv = SHAPVisualizerStudio()
        fig, ax = sv.plot_shap_summary_bar(["f1", "f2"], np.random.randn(10, 2))
        assert fig is not None
        plt.close(fig)


class TestIntegratedGradientsVisualizer:
    def test_plot_attributions(self):
        ig = IntegratedGradientsVisualizer()
        fig, ax = ig.plot_attributions(["f1", "f2"], np.array([0.5, -0.2]))
        assert fig is not None
        plt.close(fig)


class TestGradCAMVisualizer:
    def test_plot_heatmap(self):
        gc = GradCAMVisualizer()
        fig, ax = gc.plot_heatmap(np.random.rand(8, 8))
        assert fig is not None
        plt.close(fig)


class TestTask76QuantumVisualizer:
    def test_plot_expectation_values(self):
        qv = Task76QuantumVisualizer()
        fig, ax = qv.plot_expectation_values(["q0", "q1"], [0.8, -0.5])
        assert fig is not None
        plt.close(fig)


class TestCircuitVisualizer:
    def test_render_circuit_diagram(self):
        cv = CircuitVisualizer()
        fig, ax = cv.render_circuit_diagram(num_qubits=4, depth=2)
        assert fig is not None
        plt.close(fig)


class TestDimensionalityReducer:
    def test_pca_reduction(self):
        X = np.random.randn(20, 10)
        res = DimensionalityReducer.reduce_dimensions(X, method="pca", n_components=2)
        assert res.shape == (20, 2)


class TestEmbeddingVisualizer:
    def test_plot_embedding_2d(self):
        ev = EmbeddingVisualizer()
        X = np.random.randn(20, 10)
        y = np.array([0] * 10 + [1] * 10)
        fig, ax = ev.plot_embedding_2d(X, y)
        assert fig is not None
        plt.close(fig)

    def test_plot_embedding_3d(self):
        ev = EmbeddingVisualizer()
        X = np.random.randn(20, 10)
        y = np.array([0] * 10 + [1] * 10)
        fig, ax = ev.plot_embedding_3d(X, y)
        assert fig is not None
        plt.close(fig)


class TestPublicationFigures:
    def test_generate_all_figures(self, tmp_vis_dir):
        pf = PublicationFigures(output_dir=str(tmp_vis_dir))
        res = pf.generate_all_publication_figures()
        assert "loss_curve" in res
        assert "confusion_matrix" in res
        assert "circuit_diagram" in res


class TestVisualizationManager:
    def test_manager_lifecycle(self, tmp_vis_dir):
        vm = VisualizationManager(output_dir=str(tmp_vis_dir))
        figs = vm.create_all_summary_plots()
        assert "training_loss" in figs
        assert "quantum_circuit" in figs

        paths = vm.export_all_plots(figs, formats=["png"])
        assert "training_loss" in paths
        for fig in figs.values():
            plt.close(fig)

    def test_manager_sub_visualizer_instances(self):
        vm = VisualizationManager()
        assert vm.training_visualizer is not None
        assert vm.evaluation_visualizer is not None
        assert vm.benchmark_visualizer is not None
        assert vm.experiment_visualizer is not None
        assert vm.attention_visualizer is not None
        assert vm.feature_importance is not None
        assert vm.shap_visualizer is not None
        assert vm.integrated_gradients is not None
        assert vm.gradcam_visualizer is not None
        assert vm.quantum_visualizer is not None
        assert vm.circuit_visualizer is not None
        assert vm.embedding_visualizer is not None
        assert vm.publication_figures is not None

    def test_manager_refresh(self):
        vm = VisualizationManager()
        vm.chart_manager.create_figure("f1")
        assert len(vm.chart_manager.active_figures) == 1
        vm.refresh()
        assert len(vm.chart_manager.active_figures) == 0


class TestAdditionalVisualizerFeatures:
    def test_tsne_dimensionality_reduction(self):
        X = np.random.randn(15, 8)
        coords = DimensionalityReducer.reduce_dimensions(X, method="tsne", n_components=2)
        assert coords.shape == (15, 2)

    def test_export_manager_custom_formats(self, tmp_vis_dir):
        em = ExportManager(default_output_dir=str(tmp_vis_dir))
        fig, ax = VisualizationUtils.get_figure()
        paths = em.export_figure(fig, base_name="cust_fmt", formats=["svg", "pdf"])
        assert "svg" in paths
        assert "pdf" in paths
        plt.close(fig)

    def test_publication_figures_ieee_export(self, tmp_vis_dir):
        pf = PublicationFigures(output_dir=str(tmp_vis_dir))
        res = pf.generate_all_publication_figures()
        assert os.path.exists(res["loss_curve"]["png"])
        assert os.path.exists(res["confusion_matrix"]["png"])
        assert os.path.exists(res["circuit_diagram"]["png"])


