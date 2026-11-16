"""
Built-in Sample Plugins Module for Aegis Quantum AI (Task 7.7).

Defines concrete reference implementations: SampleDatasetPlugin, SampleVisualizationPlugin, SampleModelPlugin, and SampleReportPlugin.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from app.plugins.plugin_interface import (
    DatasetPlugin,
    VisualizationPlugin,
    ModelPlugin,
    ReportPlugin,
    PluginCategory,
)


class SampleDatasetPlugin(DatasetPlugin):
    """Reference Plugin loading custom synthetic cybersecurity dataset."""

    def initialize(self, context: Optional[Dict[str, Any]] = None) -> bool:
        return True

    def execute(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.load_dataset(inputs)

    def shutdown(self) -> bool:
        return True

    def metadata(self) -> Dict[str, Any]:
        return {
            "plugin_id": "sample_dataset_plugin",
            "name": "Sample Synthetic Dataset Loader",
            "category": PluginCategory.DATASET.value,
            "version": "1.0.0",
        }

    def load_dataset(self, path_or_config: Any) -> Dict[str, Any]:
        X = torch.randn(100, 30)
        y = torch.randint(0, 2, (100,))
        return {"X": X, "y": y, "num_samples": 100}


class SampleVisualizationPlugin(VisualizationPlugin):
    """Reference Plugin rendering custom anomaly scatter chart."""

    def initialize(self, context: Optional[Dict[str, Any]] = None) -> bool:
        return True

    def execute(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        chart = self.render_chart(inputs or {})
        return {"chart": chart}

    def shutdown(self) -> bool:
        return True

    def metadata(self) -> Dict[str, Any]:
        return {
            "plugin_id": "sample_vis_plugin",
            "name": "Sample Anomaly Chart Visualizer",
            "category": PluginCategory.VISUALIZATION.value,
            "version": "1.0.0",
        }

    def render_chart(self, data: Dict[str, Any]) -> Any:
        return {"title": "Custom Anomaly Chart", "status": "RENDERED"}


class SampleModelPlugin(ModelPlugin):
    """Reference Plugin providing custom MLP classification network."""

    def initialize(self, context: Optional[Dict[str, Any]] = None) -> bool:
        return True

    def execute(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cfg = inputs or {"input_dim": 30, "num_classes": 2}
        m = self.build_model(cfg)
        return {"model": m}

    def shutdown(self) -> bool:
        return True

    def metadata(self) -> Dict[str, Any]:
        return {
            "plugin_id": "sample_model_plugin",
            "name": "Sample Neural Network Architecture",
            "category": PluginCategory.MODEL.value,
            "version": "1.0.0",
        }

    def build_model(self, model_config: Dict[str, Any]) -> Any:
        in_dim = model_config.get("input_dim", 30)
        num_classes = model_config.get("num_classes", 2)
        return nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )


class SampleReportPlugin(ReportPlugin):
    """Reference Plugin exporting custom Markdown report."""

    def initialize(self, context: Optional[Dict[str, Any]] = None) -> bool:
        return True

    def execute(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        res = (inputs or {}).get("results", {"accuracy": 0.99})
        out_dir = (inputs or {}).get("output_dir", ".")
        path = self.generate_report(res, out_dir)
        return {"report_path": path}

    def shutdown(self) -> bool:
        return True

    def metadata(self) -> Dict[str, Any]:
        return {
            "plugin_id": "sample_report_plugin",
            "name": "Sample Markdown Report Exporter",
            "category": PluginCategory.REPORT.value,
            "version": "1.0.0",
        }

    def generate_report(self, results: Dict[str, Any], output_dir: str) -> str:
        path = f"{output_dir}/sample_report.md"
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Aegis Quantum AI Custom Report\n")
            for k, v in results.items():
                f.write(f"- **{k}**: {v}\n")
        return path
