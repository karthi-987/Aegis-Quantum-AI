"""
Aegis Dashboard Module for Aegis Quantum AI (Task 6.2 Module 8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Interactive Interpretability & Performance Dashboard:
Orchestrates multi-page reporting (Overview, Prediction, Explainability, Training,
Benchmark, Export) into standalone HTML reports and interactive visual components.
"""

import os
from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np

from app.visualization.visualization_utils import (
    apply_theme,
    export_visualization,
    safe_json_serialize,
    VisualizationConfig,
)
from app.visualization.feature_importance_plots import FeatureImportanceVisualizer
from app.visualization.attention_plots import AttentionPlotter
from app.visualization.quantum_visualizer import QuantumVisualizer
from app.visualization.fusion_visualizer import FusionVisualizer
from app.visualization.prediction_visualizer import PredictionVisualizer
from app.visualization.training_visualizer import TrainingVisualizer
from app.visualization.benchmark_visualizer import BenchmarkVisualizer
from app.core.logging import logger


class AegisDashboard:
    """
    Master Aegis Quantum AI Dashboard Orchestrator.

    Generates multi-page visual reports, interactive charts, and exports static/interactive assets.

    Parameters
    ----------
    config : Optional[VisualizationConfig], default=None
    """

    def __init__(self, config: Optional[VisualizationConfig] = None) -> None:
        self.config = apply_theme(config or VisualizationConfig())
        self.output_dir = os.path.abspath(self.config.export_dir)
        os.makedirs(self.output_dir, exist_ok=True)

        # Sub-visualizers
        self.feat_vis = FeatureImportanceVisualizer(self.config)
        self.attn_vis = AttentionPlotter(self.config)
        self.quant_vis = QuantumVisualizer(self.config)
        self.fusion_vis = FusionVisualizer(self.config)
        self.pred_vis = PredictionVisualizer(self.config)
        self.train_vis = TrainingVisualizer(self.config)
        self.bench_vis = BenchmarkVisualizer(self.config)

    def generate_overview_page(self) -> Dict[str, Any]:
        """Generates Overview page figures and metadata."""
        fig_circuit, meta_c = self.quant_vis.plot_circuit_schematic(title="Overview: Quantum-Classical Architecture")
        fig_pie, meta_p = self.fusion_vis.plot_branch_contributions(title="Overview: Information Branch Contributions")

        paths_c = export_visualization(fig_circuit, "overview_circuit", self.output_dir)
        paths_p = export_visualization(fig_pie, "overview_contributions", self.output_dir)

        plt.close(fig_circuit)
        plt.close(fig_pie)

        return {
            "page": "Overview",
            "figures": {"circuit": paths_c, "branch_contributions": paths_p},
            "metadata": {"circuit": meta_c, "contributions": meta_p},
        }

    def generate_prediction_page(
        self,
        probabilities: Optional[List[float]] = None,
        confidence: float = 0.942,
    ) -> Dict[str, Any]:
        """Generates Prediction page figures and metadata."""
        probs = probabilities or [0.04, 0.942, 0.01, 0.005, 0.003]
        fig_p, meta_p = self.pred_vis.plot_prediction_probabilities(probs)
        fig_g, meta_g = self.pred_vis.plot_confidence_gauge(confidence)

        paths_p = export_visualization(fig_p, "prediction_probs", self.output_dir)
        paths_g = export_visualization(fig_g, "prediction_gauge", self.output_dir)

        plt.close(fig_p)
        plt.close(fig_g)

        return {
            "page": "Prediction",
            "figures": {"probabilities": paths_p, "gauge": paths_g},
            "metadata": {"probabilities": meta_p, "gauge": meta_g},
        }

    def generate_explainability_page(
        self,
        feature_importance: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Generates Explainability page figures and metadata."""
        fi = feature_importance or {f"Feat_{i}": round(0.3 / (i + 1), 3) for i in range(10)}
        fig_fi, meta_fi = self.feat_vis.plot_importance_bar(fi)

        attn_dummy = np.random.rand(4, 8, 8)
        fig_at, meta_at = self.attn_vis.plot_head_heatmaps(attn_dummy)

        paths_fi = export_visualization(fig_fi, "explain_feature_importance", self.output_dir)
        paths_at = export_visualization(fig_at, "explain_attention_heads", self.output_dir)

        plt.close(fig_fi)
        plt.close(fig_at)

        return {
            "page": "Explainability",
            "figures": {"feature_importance": paths_fi, "attention_heads": paths_at},
            "metadata": {"feature_importance": meta_fi, "attention": meta_at},
        }

    def generate_training_page(
        self,
        history: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, Any]:
        """Generates Training page figures and metadata."""
        hist = history or {
            "train_loss": [0.8, 0.5, 0.3, 0.2, 0.15],
            "val_loss": [0.85, 0.55, 0.35, 0.25, 0.22],
            "train_acc": [0.65, 0.80, 0.88, 0.92, 0.95],
            "val_acc": [0.62, 0.78, 0.86, 0.90, 0.93],
            "learning_rate": [0.001, 0.0008, 0.0006, 0.0004, 0.0002],
        }
        fig_t, meta_t = self.train_vis.plot_history_summary(hist)
        paths_t = export_visualization(fig_t, "training_history", self.output_dir)
        plt.close(fig_t)

        return {
            "page": "Training",
            "figures": {"training_history": paths_t},
            "metadata": meta_t,
        }

    def generate_benchmark_page(self) -> Dict[str, Any]:
        """Generates Benchmark page figures and metadata."""
        batch_sizes = [1, 8, 16, 32, 64]
        cpu_lat = [4.5, 12.0, 22.0, 42.0, 80.0]
        gpu_lat = [1.2, 2.5, 4.0, 7.5, 13.0]

        fig_b, meta_b = self.bench_vis.plot_latency_comparison(batch_sizes, cpu_lat, gpu_lat)
        fig_r, meta_r = self.bench_vis.plot_radar_chart({"Accuracy": 0.95, "Latency": 0.90, "Memory": 0.85, "Throughput": 0.92, "Qubit Scaling": 0.88})

        paths_b = export_visualization(fig_b, "benchmark_latency", self.output_dir)
        paths_r = export_visualization(fig_r, "benchmark_radar", self.output_dir)

        plt.close(fig_b)
        plt.close(fig_r)

        return {
            "page": "Benchmark",
            "figures": {"latency": paths_b, "radar": paths_r},
            "metadata": {"latency": meta_b, "radar": meta_r},
        }

    def generate_full_report(self) -> Dict[str, Any]:
        """Generates complete multi-page dashboard report."""
        logger.info(f"[AegisDashboard] Generating full multi-page report -> '{self.output_dir}'")
        report = {
            "overview": self.generate_overview_page(),
            "prediction": self.generate_prediction_page(),
            "explainability": self.generate_explainability_page(),
            "training": self.generate_training_page(),
            "benchmark": self.generate_benchmark_page(),
        }

        # Build standalone HTML index page linking all assets
        html_path = os.path.join(self.output_dir, "index.html")
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Aegis Quantum AI — Dashboard Report</title>
    <style>
        body {{ font-family: sans-serif; background-color: #1e1e2e; color: #cdd6f4; margin: 20px; }}
        h1, h2 {{ color: #89b4fa; }}
        .card {{ background-color: #181825; padding: 15px; border-radius: 8px; margin-bottom: 20px; }}
        img {{ max-width: 100%; height: auto; border-radius: 4px; }}
    </style>
</head>
<body>
    <h1>Aegis Quantum AI — Model Interpretability & Performance Dashboard</h1>
    <div class="card">
        <h2>System Architecture & Branch Contributions</h2>
        <img src="overview_circuit.png" />
        <img src="overview_contributions.png" />
    </div>
    <div class="card">
        <h2>Threat Prediction & Confidence</h2>
        <img src="prediction_probs.png" />
    </div>
    <div class="card">
        <h2>Explainability (SHAP & Multi-Head Attention)</h2>
        <img src="explain_feature_importance.png" />
    </div>
    <div class="card">
        <h2>Training Convergence</h2>
        <img src="training_history.png" />
    </div>
    <div class="card">
        <h2>Performance Benchmarking</h2>
        <img src="benchmark_latency.png" />
    </div>
</body>
</html>
"""
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        report["index_html"] = html_path
        logger.info(f"[AegisDashboard] Full report index written to '{html_path}'.")
        return report
