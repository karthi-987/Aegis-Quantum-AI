"""
Model Comparison Framework Module for Aegis Quantum AI (Task 6.5 - Module 6).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Comparative Architecture & Baseline Evaluation:
Compares model architectures across Aegis variants and classical baselines:
- Aegis Small, Aegis Base, Aegis Large, Aegis Research
- Classical Transformer, CNN, MLP, Random Forest, XGBoost, SVM
Generates model ranking, leaderboard tables, percentage relative improvement, and summary matrix.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np

from app.evaluation.evaluation_utils import result_serialization, rank_scores, safe_divide
from app.evaluation.statistical_tests import StatisticalTestSuite
from app.core.logging import logger


class ModelComparisonFramework:
    """
    Model Architecture Comparison Framework for benchmarking Aegis variants against classical baselines.
    """

    SUPPORTED_MODELS = [
        "Aegis Small",
        "Aegis Base",
        "Aegis Large",
        "Aegis Research",
        "Classical Transformer",
        "CNN",
        "MLP",
        "Random Forest",
        "XGBoost",
        "SVM",
    ]

    def __init__(self, primary_metric: str = "accuracy", direction: str = "maximize") -> None:
        self.primary_metric = primary_metric
        self.direction = direction
        self.results: Dict[str, Dict[str, Any]] = {}

    def register_model_evaluation(
        self,
        model_name: str,
        metrics: Dict[str, float],
        predictions: Optional[np.ndarray] = None,
        probabilities: Optional[np.ndarray] = None,
        latency_ms: float = 0.0,
    ) -> None:
        """Registers evaluated metrics for a model architecture."""
        self.results[model_name] = {
            "model_name": model_name,
            "metrics": metrics,
            "predictions": predictions,
            "probabilities": probabilities,
            "latency_ms": latency_ms,
        }

    def generate_leaderboard(self, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Generates leaderboard ranked by primary metric.
        """
        if not self.results:
            return []

        models_list = list(self.results.values())
        def get_score(m: Dict[str, Any]) -> float:
            return float(m["metrics"].get(self.primary_metric, 0.0))

        reverse = (self.direction == "maximize")
        sorted_models = sorted(models_list, key=get_score, reverse=reverse)

        # Baseline score (lowest or first non-Aegis baseline)
        baseline_score = get_score(sorted_models[-1]) if sorted_models else 1e-6

        leaderboard = []
        for rank, m in enumerate(sorted_models, 1):
            score = get_score(m)
            rel_imp = safe_divide(score - baseline_score, abs(baseline_score), default=0.0) * 100.0

            entry = {
                "rank": rank,
                "model_name": m["model_name"],
                "primary_metric": self.primary_metric,
                "score": round(score, 4),
                "relative_improvement_pct": round(rel_imp, 2),
                "latency_ms": round(m.get("latency_ms", 0.0), 2),
                "all_metrics": result_serialization(m["metrics"]),
            }
            leaderboard.append(entry)

        if top_k:
            leaderboard = leaderboard[:top_k]

        return leaderboard

    def compute_relative_improvement(
        self,
        target_model: str = "Aegis Research",
        baseline_model: str = "Classical Transformer",
    ) -> Dict[str, float]:
        """
        Computes percentage relative improvement of target_model over baseline_model across all metrics.
        """
        if target_model not in self.results or baseline_model not in self.results:
            return {}

        target_m = self.results[target_model]["metrics"]
        base_m = self.results[baseline_model]["metrics"]

        rel_imp = {}
        for k, v in target_m.items():
            if isinstance(v, (int, float)) and k in base_m and isinstance(base_m[k], (int, float)):
                base_v = base_m[k]
                diff = v - base_v
                pct = safe_divide(diff, abs(base_v), default=0.0) * 100.0
                rel_imp[f"{k}_improvement_pct"] = round(pct, 2)

        return rel_imp

    def perform_pairwise_statistical_comparison(
        self,
        model_a: str,
        model_b: str,
        sample_scores_a: List[float],
        sample_scores_b: List[float],
    ) -> Dict[str, Any]:
        """
        Executes paired t-test and Wilcoxon significance tests between two models.
        """
        t_res = StatisticalTestSuite.paired_t_test(sample_scores_a, sample_scores_b)
        w_res = StatisticalTestSuite.wilcoxon_signed_rank_test(sample_scores_a, sample_scores_b)

        return {
            "model_a": model_a,
            "model_b": model_b,
            "t_test": t_res.to_dict(),
            "wilcoxon_test": w_res.to_dict(),
            "is_statistically_significant": t_res.decision == "reject_null",
        }
