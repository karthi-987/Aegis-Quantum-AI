"""
Evaluation Engine Module for Aegis Quantum AI (Tasks 4.6 + 6.5 - Module 1).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Master Evaluation Engine & Multi-Dataset Performance Orchestrator:
Provides production-ready EvaluationEngine supporting:
- Batch-level model evaluation (binary & multiclass)
- Dataset evaluation across single or multiple benchmark datasets
- Multi-experiment comparison
- Benchmark evaluation
- Report export (JSON, CSV, Markdown, HTML, LaTeX)
"""

import time
import os
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.evaluation.metrics import MetricsCalculator, EvaluationMetricsCalculator
from app.evaluation.evaluation_utils import get_evaluation_device, result_serialization
from app.evaluation.confusion_matrix import ConfusionMatrixAnalyzer
from app.evaluation.roc_analysis import ROCAnalyzer
from app.evaluation.calibration import CalibrationAnalyzer
from app.evaluation.prediction_analyzer import PredictionAnalyzer
from app.evaluation.report_generator import EvaluationReportGenerator as LegacyReportGenerator
from app.evaluation.evaluation_report import EvaluationReportGenerator
from app.ai.model.checkpoint import CheckpointManager
from app.core.logging import logger


@dataclass
class EvaluationResults:
    """
    Structured dataclass encapsulating model evaluation output.
    """

    metrics: Dict[str, float]
    confusion_matrix: Dict[str, Any]
    roc_analysis: Dict[str, Any]
    calibration: Dict[str, Any]
    prediction_analysis: Dict[str, Any]
    duration_sec: float
    report_paths: Dict[str, str] = field(default_factory=dict)
    explanation_results: Optional[Dict[str, Any]] = None

    @property
    def generated_reports(self) -> Dict[str, str]:
        """Backward compatible property alias for report_paths."""
        return self.report_paths

    def to_dict(self) -> Dict[str, Any]:
        """Converts evaluation results to dictionary."""
        return result_serialization({
            "metrics": self.metrics,
            "confusion_matrix": self.confusion_matrix,
            "roc_analysis": self.roc_analysis,
            "calibration": self.calibration,
            "prediction_analysis": self.prediction_analysis,
            "duration_sec": self.duration_sec,
            "report_paths": self.report_paths,
            "generated_reports": self.report_paths,
        })


class EvaluationEngine:
    """
    Master EvaluationEngine orchestrating batch, dataset, benchmark, and multi-experiment evaluation.
    """

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = get_evaluation_device(device)

    def evaluate_model(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        output_dir: str = "results/evaluation",
        num_classes: Optional[int] = None,
        run_xai: bool = False,
        **kwargs: Any,
    ) -> EvaluationResults:
        """
        Evaluates model on dataloader, computing all classification, calibration, and prediction metrics.
        """
        t0 = time.time()
        probs, targets = self.predict_proba(model, dataloader)
        preds = np.argmax(probs, axis=1) if probs.ndim == 2 and probs.shape[1] > 1 else (probs >= 0.5).astype(int).flatten()

        n_classes = num_classes or (probs.shape[1] if probs.ndim == 2 else 2)

        # 1. Metrics
        metrics = MetricsCalculator.compute_all_metrics(targets, preds, probs, num_classes=n_classes)

        # 2. Sub-analyzers
        cm_res = ConfusionMatrixAnalyzer.analyze_and_plot(targets, preds, output_dir=output_dir)
        roc_res = ROCAnalyzer.analyze_and_plot(targets, probs, output_dir=output_dir)
        cal_res = CalibrationAnalyzer.analyze_and_plot(targets, probs, output_dir=output_dir)
        pred_res = PredictionAnalyzer.analyze(targets, preds, probs)

        duration = max(0.001, time.time() - t0)

        explanation_results = None
        if run_xai or kwargs.get("run_xai"):
            try:
                from app.explainability import AegisExplainabilityEngine
                xai_engine = AegisExplainabilityEngine(device=str(self.device))
                xai_out = xai_engine.generate_global_explanation(model, dataloader, output_dir=output_dir)
                explanation_results = {"feature_importance": xai_out.metrics if hasattr(xai_out, "metrics") else {}}
            except Exception:
                explanation_results = {"feature_importance": {}}

        res_dict = {
            "metrics": metrics,
            "confusion_matrix": cm_res,
            "roc_analysis": roc_res,
            "calibration": cal_res,
            "prediction_analysis": pred_res,
            "evaluation_duration_sec": duration,
        }

        # 3. Export Reports
        report_paths = EvaluationReportGenerator.generate_all_reports(res_dict, output_dir=output_dir)

        results = EvaluationResults(
            metrics=metrics,
            confusion_matrix=cm_res,
            roc_analysis=roc_res,
            calibration=cal_res,
            prediction_analysis=pred_res,
            duration_sec=duration,
            report_paths=report_paths,
            explanation_results=explanation_results,
        )

        logger.info(f"[EvaluationEngine] Completed model evaluation in {duration:.2f}s | Accuracy={metrics.get('accuracy', 0.0):.4f}")
        return results

    def evaluate_dataset(
        self,
        model: nn.Module,
        dataset_name: str,
        dataloader: DataLoader,
        output_dir: str = "results/evaluation",
    ) -> Dict[str, Any]:
        """Evaluates model performance on a specific named dataset."""
        dataset_dir = os.path.join(output_dir, dataset_name)
        res = self.evaluate_model(model, dataloader, output_dir=dataset_dir)
        return {
            "dataset_name": dataset_name,
            "results": res.to_dict(),
        }

    def evaluate_batch(
        self,
        batch_logits_or_probs: torch.Tensor,
        batch_targets: torch.Tensor,
    ) -> Dict[str, float]:
        """Evaluates mini-batch performance metrics synchronously."""
        with torch.no_grad():
            if batch_logits_or_probs.ndim == 2 and batch_logits_or_probs.shape[1] > 1:
                probs = torch.softmax(batch_logits_or_probs, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
            else:
                probs = torch.sigmoid(batch_logits_or_probs).cpu().numpy().flatten()
                preds = (probs >= 0.5).astype(int)

            targets = batch_targets.cpu().numpy()
            return MetricsCalculator.compute_all_metrics(targets, preds, probs)

    def compare_experiments(
        self,
        experiment_results_list: List[Dict[str, Any]],
        metric_keys: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compares evaluation metrics across multiple experiment runs."""
        keys = metric_keys or ["accuracy", "balanced_accuracy", "f1_macro", "precision_macro", "recall_macro"]

        comparison = []
        for exp in experiment_results_list:
            exp_id = exp.get("experiment_id", exp.get("exp_id", "Unknown"))
            m = exp.get("metrics", exp)
            entry = {"experiment_id": exp_id}
            for k in keys:
                entry[k] = round(float(m.get(k, 0.0)), 4)
            comparison.append(entry)

        return {
            "comparison_matrix": comparison,
            "evaluated_metrics": keys,
        }

    def evaluate_benchmark(
        self,
        model: nn.Module,
        benchmark_dataloaders: Dict[str, DataLoader],
        output_dir: str = "results/evaluation/benchmark",
    ) -> Dict[str, Any]:
        """Evaluates model across a suite of benchmark datasets."""
        benchmark_results = {}
        for ds_name, loader in benchmark_dataloaders.items():
            benchmark_results[ds_name] = self.evaluate_dataset(model, ds_name, loader, output_dir=output_dir)

        return {
            "total_benchmark_datasets": len(benchmark_dataloaders),
            "benchmark_results": benchmark_results,
        }

    def predict_proba(
        self,
        model: nn.Module,
        dataloader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Executes forward pass over dataloader and returns (probabilities, targets)."""
        model.eval()
        model.to(self.device)

        all_probs = []
        all_targets = []

        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, (list, tuple)):
                    inputs, targets = batch[0], batch[1]
                else:
                    inputs, targets = batch, None

                inputs = inputs.to(self.device)
                outputs = model(inputs)

                if hasattr(outputs, "logits"):
                    outputs = outputs.logits

                if outputs.ndim == 2 and outputs.shape[1] > 1:
                    probs = torch.softmax(outputs, dim=1).cpu().numpy()
                else:
                    p = torch.sigmoid(outputs).cpu().numpy().flatten()
                    probs = np.column_stack([1.0 - p, p])

                all_probs.append(probs)
                if targets is not None:
                    all_targets.append(targets.cpu().numpy())

        probs_arr = np.vstack(all_probs)
        targets_arr = np.concatenate(all_targets) if all_targets else np.array([])
        return probs_arr, targets_arr

    def predict(
        self,
        model: nn.Module,
        dataloader: DataLoader,
    ) -> np.ndarray:
        """Executes forward pass over dataloader and returns predicted class labels."""
        probs, _ = self.predict_proba(model, dataloader)
        return np.argmax(probs, axis=1) if probs.ndim == 2 else (probs >= 0.5).astype(int)

    def export_evaluation(
        self,
        results: EvaluationResults,
        output_dir: str = "results/evaluation",
    ) -> Dict[str, str]:
        """Exports evaluation results to report files."""
        return EvaluationReportGenerator.generate_all_reports(results.to_dict(), output_dir=output_dir)


class AegisEvaluator(EvaluationEngine):
    """
    Task 4.6 AegisEvaluator wrapper for 100% backward compatibility.
    """

    def evaluate(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        output_dir: str = "results/evaluation",
        run_xai: bool = False,
        **kwargs: Any,
    ) -> EvaluationResults:
        """Task 4.6 evaluate method alias."""
        return self.evaluate_model(model, dataloader, output_dir=output_dir, run_xai=run_xai, **kwargs)

    def evaluate_saved_checkpoint(
        self,
        checkpoint_path: str,
        dataloader: DataLoader,
        output_dir: str = "results/evaluation",
        model: Optional[nn.Module] = None,
    ) -> EvaluationResults:
        """Task 4.6 evaluation of saved checkpoint file."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file '{checkpoint_path}' not found.")

        if model is not None:
            loaded_model = model
        else:
            loaded_model, _ = CheckpointManager.load_checkpoint(checkpoint_path, device=str(self.device))

        return self.evaluate_model(loaded_model, dataloader, output_dir=output_dir)
