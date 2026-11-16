"""
Experiment Summary Generator Module for Aegis Quantum AI (Task 6.6 - Module 7).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Publication Experiment Aggregation Engine:
Consolidates and summarizes end-to-end experiment artifacts for IEEE publications:
- Model Architecture Configuration
- Training Hyperparameters
- Dataset Metadata & Characteristics
- Empirical Evaluation Metrics & Confidence Intervals
- Hardware Platform & Compute Infrastructure
- Software Package Dependency Versions (PyTorch, Pennylane, Python, Scipy)
"""

import sys
import platform
from typing import Dict, Any, Optional
import torch

from app.publication.publication_utils import serialize_publication_data, format_number


class ExperimentSummaryGenerator:
    """
    Experiment Summary Generator consolidating hardware, software, model, dataset, and evaluation results.
    """

    @classmethod
    def generate_summary(
        cls,
        model_config: Optional[Dict[str, Any]] = None,
        training_config: Optional[Dict[str, Any]] = None,
        dataset_info: Optional[Dict[str, Any]] = None,
        evaluation_results: Optional[Dict[str, Any]] = None,
        benchmark_results: Optional[Dict[str, Any]] = None,
        xai_results: Optional[Dict[str, Any]] = None,
        hpo_results: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generates comprehensive publication experiment summary dictionary."""

        env_info = {
            "python_version": sys.version.split()[0],
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "operating_system": platform.platform(),
        }

        summary = {
            "environment": env_info,
            "model_config": model_config or {},
            "training_config": training_config or {},
            "dataset_info": dataset_info or {},
            "evaluation_results": evaluation_results or {},
            "benchmark_results": benchmark_results or {},
            "explainability_results": xai_results or {},
            "optimization_results": hpo_results or {},
        }

        return serialize_publication_data(summary)

    @classmethod
    def generate_text_summary(cls, summary_data: Dict[str, Any]) -> str:
        """Generates formatted publication text summary string."""
        lines = [
            "=================================================================",
            "             AEGIS QUANTUM AI EXPERIMENT SUMMARY                 ",
            "=================================================================",
            f"OS / Hardware : {summary_data['environment']['operating_system']} | {summary_data['environment']['device_name']}",
            f"PyTorch / Python: {summary_data['environment']['pytorch_version']} | Python {summary_data['environment']['python_version']}",
            "-----------------------------------------------------------------",
        ]

        eval_res = summary_data.get("evaluation_results", {})
        metrics = eval_res.get("metrics", eval_res)
        if metrics and isinstance(metrics, dict):
            lines.append("PRIMARY EVALUATION METRICS:")
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    lines.append(f"  - {k}: {format_number(v)}")

        lines.append("=================================================================")
        return "\n".join(lines)
