"""
Explanation Statistics Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationStatistics class for statistical analysis of feature importance distributions,
entropy, sparsity, top-k coverage, ranking agreements, and batch summary metrics.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from scipy import stats

from app.explainability.explanation_result import ExplanationResult


class ExplanationStatistics:
    """
    Statistical Computation Engine for XAI Feature Importance Distributions.
    """

    @classmethod
    def compute_summary(
        cls,
        importance_input: Union[ExplanationResult, Dict[str, float], List[float], np.ndarray],
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Computes statistical summary across a feature importance vector or ExplanationResult.

        Parameters
        ----------
        importance_input : Union[ExplanationResult, Dict[str, float], List[float], np.ndarray]
        top_k : int, default=10

        Returns
        -------
        Dict[str, Any]
        """
        if isinstance(importance_input, ExplanationResult):
            vec = cls._extract_vector(importance_input.feature_importance)
        else:
            vec = cls._extract_vector(importance_input)

        if len(vec) == 0:
            return {"count": 0, "mean": 0.0, "entropy": 0.0, "sparsity": 1.0}

        abs_vec = np.abs(vec)
        norm_vec = abs_vec / (np.sum(abs_vec) + 1e-12)

        # Entropy calculation
        entropy_val = float(stats.entropy(norm_vec + 1e-12))

        # Sparsity calculation (< 1% of mean importance)
        threshold = 0.01 * (np.mean(abs_vec) + 1e-12)
        sparsity_val = float(np.mean(abs_vec <= threshold))

        # Top-k Coverage
        sorted_norm = np.sort(norm_vec)[::-1]
        top_k_cov = float(np.sum(sorted_norm[:top_k]))

        hist_counts, hist_edges = np.histogram(vec, bins=10)

        return {
            "count": len(vec),
            "mean": float(np.mean(vec)),
            "median": float(np.median(vec)),
            "variance": float(np.var(vec)),
            "std_dev": float(np.std(vec)),
            "min": float(np.min(vec)),
            "max": float(np.max(vec)),
            "entropy": entropy_val,
            "sparsity": sparsity_val,
            "top_k_coverage": top_k_cov,
            "quantiles": {
                "q25": float(np.percentile(vec, 25)),
                "q50": float(np.percentile(vec, 50)),
                "q75": float(np.percentile(vec, 75)),
            },
            "histogram": {
                "counts": hist_counts.tolist(),
                "bin_edges": hist_edges.tolist(),
            },
        }

    @classmethod
    def compute_batch_summary(cls, results: List[ExplanationResult]) -> Dict[str, Any]:
        """Computes aggregate statistical summary over a list of ExplanationResult objects."""
        if not results:
            return {"total_explanations": 0}

        exec_times = [r.execution_time for r in results]
        confidences = [r.confidence for r in results]
        entropies = []
        sparsities = []

        for r in results:
            sum_dict = cls.compute_summary(r)
            entropies.append(sum_dict.get("entropy", 0.0))
            sparsities.append(sum_dict.get("sparsity", 0.0))

        return {
            "total_explanations": len(results),
            "mean_execution_time": float(np.mean(exec_times)),
            "std_execution_time": float(np.std(exec_times)),
            "mean_confidence": float(np.mean(confidences)),
            "min_confidence": float(np.min(confidences)),
            "max_confidence": float(np.max(confidences)),
            "mean_entropy": float(np.mean(entropies)),
            "mean_sparsity": float(np.mean(sparsities)),
        }

    @classmethod
    def ranking_agreement(
        cls,
        importance_a: Union[Dict[str, float], np.ndarray, List[float]],
        importance_b: Union[Dict[str, float], np.ndarray, List[float]],
    ) -> Dict[str, float]:
        """Computes Spearman rank correlation and Kendall Tau rank agreement between two vectors."""
        vec_a, vec_b = cls._align_vectors(importance_a, importance_b)
        if len(vec_a) < 2:
            return {"spearman_rho": 1.0, "kendall_tau": 1.0}

        rho, spearman_p = stats.spearmanr(vec_a, vec_b)
        tau, kendall_p = stats.kendalltau(vec_a, vec_b)

        return {
            "spearman_rho": float(rho) if not np.isnan(rho) else 0.0,
            "spearman_pvalue": float(spearman_p) if not np.isnan(spearman_p) else 1.0,
            "kendall_tau": float(tau) if not np.isnan(tau) else 0.0,
            "kendall_pvalue": float(kendall_p) if not np.isnan(kendall_p) else 1.0,
        }

    @classmethod
    def _extract_vector(cls, val: Any) -> np.ndarray:
        """Converts dict, list, or tensor into flat numpy array."""
        if isinstance(val, dict):
            return np.array(list(val.values()), dtype=np.float64)
        elif isinstance(val, (list, tuple)):
            return np.array(val, dtype=np.float64)
        elif isinstance(val, np.ndarray):
            return val.flatten().astype(np.float64)
        elif hasattr(val, "detach"):
            return val.detach().cpu().numpy().flatten().astype(np.float64)
        return np.array([], dtype=np.float64)

    @classmethod
    def _align_vectors(cls, a: Any, b: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Aligns two importance vectors by feature keys or index dimensions."""
        if isinstance(a, dict) and isinstance(b, dict):
            common_keys = [k for k in a if k in b]
            vec_a = np.array([a[k] for k in common_keys], dtype=np.float64)
            vec_b = np.array([b[k] for k in common_keys], dtype=np.float64)
            return vec_a, vec_b
        vec_a = cls._extract_vector(a)
        vec_b = cls._extract_vector(b)
        min_len = min(len(vec_a), len(vec_b))
        return vec_a[:min_len], vec_b[:min_len]
