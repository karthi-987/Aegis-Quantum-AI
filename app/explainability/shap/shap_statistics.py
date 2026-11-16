"""
SHAP Statistics Module for Aegis Quantum AI (Task 7.2).

Defines SHAPStatistics class for calculating mean absolute SHAP attributions, variance,
feature stability scores, ranking consistency, top-k agreement, sparsity, and entropy.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from scipy import stats

from app.explainability.xai_utils import to_numpy, normalize_importance_scores


class SHAPStatistics:
    """
    Statistical metrics and distribution analyzer for SHAP values.
    """

    @classmethod
    def compute_shap_statistics(
        cls,
        shap_values: Union[np.ndarray, List[np.ndarray]],
        feature_names: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Computes statistical summary across SHAP values matrix.

        Parameters
        ----------
        shap_values : Union[np.ndarray, List[np.ndarray]]
        feature_names : Optional[List[str]], default=None
        top_k : int, default=10

        Returns
        -------
        Dict[str, Any]
        """
        s_arr = cls._flatten_shap_values(shap_values)
        if s_arr.size == 0:
            return {"count": 0, "mean_abs_shap": {}}

        if s_arr.ndim == 1:
            s_arr = s_arr.reshape(1, -1)

        num_samples, num_features = s_arr.shape
        names = feature_names or [f"feature_{i}" for i in range(num_features)]
        if len(names) != num_features:
            names = [f"feature_{i}" for i in range(num_features)]

        abs_shap = np.abs(s_arr)
        mean_abs = np.mean(abs_shap, axis=0)
        var_shap = np.var(s_arr, axis=0)
        std_shap = np.std(s_arr, axis=0)

        # Sparsity (< 1% of mean max attribution)
        threshold = 0.01 * (np.max(mean_abs) + 1e-12)
        sparsity_val = float(np.mean(abs_shap <= threshold))

        # Entropy calculation
        norm_mean = normalize_importance_scores(mean_abs)
        entropy_val = float(stats.entropy(norm_mean + 1e-12))

        # Feature Stability (Inverse Variance of Normalized Ranks)
        ranks = np.argsort(np.argsort(-abs_shap, axis=1), axis=1)
        rank_var = np.var(ranks, axis=0)
        stability_scores = 1.0 / (1.0 + rank_var)

        # Build feature dictionaries
        mean_abs_dict = {names[i]: float(mean_abs[i]) for i in range(num_features)}
        var_dict = {names[i]: float(var_shap[i]) for i in range(num_features)}
        std_dict = {names[i]: float(std_shap[i]) for i in range(num_features)}
        stability_dict = {names[i]: float(stability_scores[i]) for i in range(num_features)}

        # Ranking consistency across first half vs second half if batch size >= 4
        ranking_consistency = 1.0
        if num_samples >= 4:
            mid = num_samples // 2
            h1_mean = np.mean(abs_shap[:mid], axis=0)
            h2_mean = np.mean(abs_shap[mid:], axis=0)
            rho, _ = stats.spearmanr(h1_mean, h2_mean)
            ranking_consistency = float(rho) if not np.isnan(rho) else 1.0

        return {
            "num_samples": num_samples,
            "num_features": num_features,
            "mean_abs_shap": mean_abs_dict,
            "variance": var_dict,
            "std_dev": std_dict,
            "feature_stability": stability_dict,
            "overall_feature_stability": float(np.mean(stability_scores)),
            "ranking_consistency_spearman": ranking_consistency,
            "sparsity": sparsity_val,
            "entropy": entropy_val,
            "top_k_coverage": float(np.sum(np.sort(norm_mean)[::-1][:top_k])),
        }

    @classmethod
    def compute_top_k_agreement(
        cls,
        shap_values_a: Union[np.ndarray, List[np.ndarray]],
        shap_values_b: Union[np.ndarray, List[np.ndarray]],
        top_k: int = 10,
    ) -> float:
        """Computes top-k ranking agreement overlap between two SHAP matrices."""
        stats_a = cls.compute_shap_statistics(shap_values_a, top_k=top_k)
        stats_b = cls.compute_shap_statistics(shap_values_b, top_k=top_k)

        top_a = set(sorted(stats_a["mean_abs_shap"], key=stats_a["mean_abs_shap"].get, reverse=True)[:top_k])
        top_b = set(sorted(stats_b["mean_abs_shap"], key=stats_b["mean_abs_shap"].get, reverse=True)[:top_k])

        intersection = len(top_a.intersection(top_b))
        return float(intersection / top_k) if top_k > 0 else 1.0

    @classmethod
    def _flatten_shap_values(cls, shap_values: Any) -> np.ndarray:
        """Helper standardizing raw SHAP value structure into 2D numpy matrix."""
        if isinstance(shap_values, dict):
            if not shap_values:
                return np.array([])
            return np.array(list(shap_values.values()), dtype=np.float32).reshape(1, -1)

        if isinstance(shap_values, list):
            if len(shap_values) > 0:
                s = to_numpy(shap_values[0])
            else:
                return np.array([])
        else:
            s = to_numpy(shap_values)

        if s.ndim == 0 or s.size == 0:
            return np.array([])
        if s.ndim == 1:
            s = s.reshape(1, -1)
        elif s.ndim == 3:
            s = np.mean(np.abs(s), axis=0) if s.shape[0] > 1 else s[0]
        return s
