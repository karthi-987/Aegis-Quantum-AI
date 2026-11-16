"""
Explanation Comparator Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationComparator for calculating agreement metrics across explanation objects,
explainers, datasets, and model versions (Cosine, Spearman, Pearson, Jaccard, Top-k overlap, Kendall Tau).
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from scipy import stats

from app.explainability.explanation_result import ExplanationResult
from app.explainability.explanation_statistics import ExplanationStatistics


class ExplanationComparator:
    """
    Comparison Engine for evaluating agreement across XAI explanation methods and models.
    """

    @classmethod
    def compare_results(
        cls,
        result_a: ExplanationResult,
        result_b: ExplanationResult,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Calculates similarity and ranking agreement metrics between two ExplanationResult objects.

        Parameters
        ----------
        result_a : ExplanationResult
        result_b : ExplanationResult
        top_k : int, default=10

        Returns
        -------
        Dict[str, Any]
        """
        vec_a, vec_b = ExplanationStatistics._align_vectors(
            result_a.feature_importance, result_b.feature_importance
        )

        # 1. Cosine Similarity
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        cosine_sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b + 1e-12)) if norm_a > 0 and norm_b > 0 else 0.0

        # 2. Pearson & Spearman Correlation
        pearson_r = 0.0
        if len(vec_a) > 1 and np.std(vec_a) > 0 and np.std(vec_b) > 0:
            pearson_r = float(stats.pearsonr(vec_a, vec_b)[0])

        ranking_stats = ExplanationStatistics.ranking_agreement(result_a.feature_importance, result_b.feature_importance)

        # 3. Top-k Features & Jaccard Overlap
        top_a_names = set(cls._extract_top_names(result_a, top_k))
        top_b_names = set(cls._extract_top_names(result_b, top_k))

        intersection = len(top_a_names.intersection(top_b_names))
        union = len(top_a_names.union(top_b_names))
        jaccard_sim = float(intersection / union) if union > 0 else 1.0
        denom = min(top_k, max(len(top_a_names), len(top_b_names)))
        top_k_overlap = float(intersection / denom) if denom > 0 else 1.0

        # Overall Composite Agreement Score [0, 1]
        agreement_score = float(np.clip((cosine_sim + max(0, pearson_r) + jaccard_sim) / 3.0, 0.0, 1.0))

        return {
            "method_a": result_a.explanation_method,
            "method_b": result_b.explanation_method,
            "cosine_similarity": cosine_sim,
            "pearson_correlation": pearson_r,
            "spearman_rho": ranking_stats["spearman_rho"],
            "kendall_tau": ranking_stats["kendall_tau"],
            "top_k_overlap": top_k_overlap,
            "jaccard_similarity": jaccard_sim,
            "agreement_score": agreement_score,
            "top_k": top_k,
            "common_features": list(top_a_names.intersection(top_b_names)),
        }

    @classmethod
    def compare_multiple(
        cls,
        results: List[ExplanationResult],
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Computes pairwise agreement comparison matrix across a list of ExplanationResult objects.

        Parameters
        ----------
        results : List[ExplanationResult]
        top_k : int, default=10

        Returns
        -------
        Dict[str, Any]
        """
        n = len(results)
        if n == 0:
            return {}

        methods = [f"{r.explanation_method}_{i}" for i, r in enumerate(results)]
        agreement_matrix = np.ones((n, n), dtype=np.float64)

        pairwise_details = []

        for i in range(n):
            for j in range(i + 1, n):
                comp = cls.compare_results(results[i], results[j], top_k=top_k)
                score = comp["agreement_score"]
                agreement_matrix[i, j] = score
                agreement_matrix[j, i] = score
                pairwise_details.append(comp)

        avg_agreement = float(np.mean([p["agreement_score"] for p in pairwise_details])) if pairwise_details else 1.0

        return {
            "num_explainers": n,
            "methods": methods,
            "mean_agreement_score": avg_agreement,
            "agreement_matrix": agreement_matrix.tolist(),
            "pairwise_comparisons": pairwise_details,
        }

    @classmethod
    def generate_comparison_report(cls, results: List[ExplanationResult], top_k: int = 10) -> str:
        """Generates formatted Markdown comparison report across multiple explainers."""
        summary = cls.compare_multiple(results, top_k=top_k)
        lines = [
            "# XAI Explainer Comparison Report",
            "",
            f"- **Number of Explainers**: `{summary.get('num_explainers', 0)}`",
            f"- **Mean Agreement Score**: `{summary.get('mean_agreement_score', 0.0):.4f}`",
            f"- **Top-K Analyzed**: `{top_k}`",
            "",
            "## Pairwise Explainer Agreement",
            "",
            "| Explainer A | Explainer B | Cosine Sim | Spearman Rho | Top-K Overlap | Agreement Score |",
            "|-------------|-------------|------------|--------------|---------------|-----------------|",
        ]

        for p in summary.get("pairwise_comparisons", []):
            lines.append(
                f"| `{p['method_a']}` | `{p['method_b']}` | {p['cosine_similarity']:.4f} | "
                f"{p['spearman_rho']:.4f} | {p['top_k_overlap']:.4f} | **{p['agreement_score']:.4f}** |"
            )

        return "\n".join(lines)

    @classmethod
    def _extract_top_names(cls, result: ExplanationResult, top_k: int) -> List[str]:
        """Extracts top feature names from ExplanationResult."""
        if result.top_features:
            return [feat for feat, _ in result.top_features[:top_k]]
        elif isinstance(result.feature_importance, dict):
            sorted_items = sorted(result.feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
            return [feat for feat, _ in sorted_items[:top_k]]
        return []
