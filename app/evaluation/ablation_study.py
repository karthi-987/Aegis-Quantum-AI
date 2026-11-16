"""
Ablation Study Framework Module for Aegis Quantum AI (Task 6.5 - Module 7).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Architectural Component Ablation Study & Sensitivity Analysis:
Quantifies performance drop when removing core components:
- Transformer encoder, Quantum Encoder, VQC, Residual Hybrid Fusion
- Threat Attention refinement, Classifier, Loss Function, Optimization strategy
Computes relative importance rankings and generates formal ablation report artifacts.
"""

from typing import Dict, Any, List, Optional, Tuple, Callable
import numpy as np

from app.evaluation.evaluation_utils import result_serialization, safe_divide, rank_scores
from app.core.logging import logger


class AblationStudyFramework:
    """
    Ablation Study Framework for evaluating component contribution in Aegis Quantum AI architecture.
    """

    COMPONENTS = [
        "Transformer",
        "Quantum Encoder",
        "VQC",
        "Residual Hybrid Fusion",
        "Threat Attention",
        "Classifier",
        "Loss Function",
        "Optimization",
    ]

    def __init__(self, full_model_metrics: Dict[str, float], target_metric: str = "accuracy") -> None:
        self.full_model_metrics = full_model_metrics
        self.target_metric = target_metric
        self.baseline_score = float(full_model_metrics.get(target_metric, 0.0))
        self.ablation_results: Dict[str, Dict[str, Any]] = {}

    def register_ablated_variant(
        self,
        component_name: str,
        ablated_metrics: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        Registers metrics obtained when removing or replacing a specific architecture component.
        """
        ablated_score = float(ablated_metrics.get(self.target_metric, 0.0))

        # Absolute & Percentage performance drop
        if "loss" in self.target_metric:
            perf_drop = ablated_score - self.baseline_score  # Higher loss = drop
        else:
            perf_drop = self.baseline_score - ablated_score  # Lower accuracy = drop

        pct_drop = safe_divide(perf_drop, abs(self.baseline_score), default=0.0) * 100.0

        entry = {
            "component_removed": component_name,
            "target_metric": self.target_metric,
            "full_model_score": round(self.baseline_score, 4),
            "ablated_model_score": round(ablated_score, 4),
            "performance_drop": round(perf_drop, 4),
            "performance_drop_pct": round(pct_drop, 2),
            "ablated_metrics": result_serialization(ablated_metrics),
        }

        self.ablation_results[component_name] = entry
        return entry

    def generate_importance_ranking(self) -> List[Dict[str, Any]]:
        return self.compute_component_rankings()

    def compute_component_rankings(self) -> List[Dict[str, Any]]:
        """
        Ranks architectural components by performance drop (higher drop = higher importance).
        """
        if not self.ablation_results:
            return []

        items = list(self.ablation_results.values())
        items.sort(key=lambda x: x["performance_drop"], reverse=True)

        ranked = []
        for rank, item in enumerate(items, 1):
            entry = item.copy()
            entry["importance_rank"] = rank
            ranked.append(entry)

        return ranked

    def generate_ablation_report(self) -> Dict[str, Any]:
        return self.create_report()

    def create_report(self) -> Dict[str, Any]:
        """Generates comprehensive ablation study report dictionary."""
        rankings = self.compute_component_rankings()

        most_critical = rankings[0]["component_removed"] if rankings else "N/A"
        least_critical = rankings[-1]["component_removed"] if rankings else "N/A"

        return {
            "baseline_score": self.baseline_score,
            "target_metric": self.target_metric,
            "total_ablations": len(self.ablation_results),
            "most_critical_component": most_critical,
            "least_critical_component": least_critical,
            "component_importance_ranking": rankings,
        }

    generate_ablation_report = create_report
