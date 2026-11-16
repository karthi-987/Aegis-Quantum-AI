"""
Statistical Analysis Module for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Performs rigorous statistical significance testing across model comparisons,
following IEEE publication standards for IDS evaluation:

  - Paired t-test     : Aegis vs each baseline per dataset (F1 macro)
  - Wilcoxon signed-rank test : non-parametric alternative (assumes non-normality)
  - Friedman test     : simultaneous comparison across K models (multi-dataset)
  - Effect sizes      : Cohen's d for paired tests, rank-biserial for Wilcoxon
  - Significance markers: *(p<0.05), **(p<0.01), ***(p<0.001)

Uses the existing StatisticalTestSuite from app.evaluation.statistical_tests.

Reference:
  Demsar (2006) "Statistical comparisons of classifiers over multiple data sets."
  JMLR 7:1–30.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.evaluation.statistical_tests import StatisticalTestSuite, StatisticalTestResult
from app.core.logging import logger


# ---------------------------------------------------------------------------
# Significance marker helper
# ---------------------------------------------------------------------------

def significance_marker(p_value: float) -> str:
    """Returns a significance marker string for a p-value."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ComparisonTestResult:
    """Stores one pairwise statistical comparison."""

    model_a: str = ""
    model_b: str = ""
    metric: str = "f1_macro"
    dataset_context: str = "all_datasets"
    paired_t: Optional[StatisticalTestResult] = None
    wilcoxon: Optional[StatisticalTestResult] = None
    significance_marker_t: str = "ns"
    significance_marker_w: str = "ns"
    mean_a: float = 0.0
    mean_b: float = 0.0
    delta: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "metric": self.metric,
            "dataset_context": self.dataset_context,
            "mean_a": round(self.mean_a, 6),
            "mean_b": round(self.mean_b, 6),
            "delta": round(self.delta, 6),
            "paired_t": self.paired_t.to_dict() if self.paired_t else None,
            "wilcoxon": self.wilcoxon.to_dict() if self.wilcoxon else None,
            "significance_t": self.significance_marker_t,
            "significance_w": self.significance_marker_w,
        }


# ---------------------------------------------------------------------------
# Analyser
# ---------------------------------------------------------------------------

class CampaignStatisticalAnalyzer:
    """
    Runs all pairwise significance tests for the campaign.

    Parameters
    ----------
    alpha : float
        Significance level (default 0.05).
    metric : str
        Primary metric for comparisons (default 'f1_macro').
    """

    def __init__(self, alpha: float = 0.05, metric: str = "f1_macro") -> None:
        self.alpha = alpha
        self.metric = metric

    def compare_aegis_vs_baselines(
        self,
        aegis_scores: Dict[str, List[float]],
        baseline_scores: Dict[str, List[float]],
        dataset_context: str = "all_datasets",
    ) -> List[ComparisonTestResult]:
        """
        Compares Aegis model against each baseline using paired t-test + Wilcoxon.

        Parameters
        ----------
        aegis_scores : Dict[str, List[float]]
            Mapping of Aegis preset → list of metric values (one per seed/fold).
        baseline_scores : Dict[str, List[float]]
            Mapping of baseline name → list of metric values.
        dataset_context : str
            Description of dataset context for reporting.

        Returns
        -------
        List[ComparisonTestResult]
        """
        results = []

        for aegis_name, a_values in aegis_scores.items():
            for baseline_name, b_values in baseline_scores.items():
                result = self._run_comparison(
                    model_a=aegis_name,
                    model_b=baseline_name,
                    values_a=a_values,
                    values_b=b_values,
                    dataset_context=dataset_context,
                )
                results.append(result)
                logger.debug(
                    f"[Stats] {aegis_name} vs {baseline_name}: "
                    f"Δ={result.delta:+.4f} "
                    f"p(t)={result.paired_t.p_value:.4f}{result.significance_marker_t}"
                )

        return results

    def compare_aegis_vs_ablations(
        self,
        full_scores: List[float],
        ablation_scores: Dict[str, List[float]],
        dataset_context: str = "ablation_dataset",
    ) -> List[ComparisonTestResult]:
        """
        Compares full Aegis model against each ablation variant.

        Parameters
        ----------
        full_scores : List[float]
            Metric values for the full model (one per seed/fold).
        ablation_scores : Dict[str, List[float]]
            Mapping of variant name → list of metric values.

        Returns
        -------
        List[ComparisonTestResult]
        """
        results = []
        for variant_name, b_values in ablation_scores.items():
            result = self._run_comparison(
                model_a="Aegis_Full",
                model_b=f"Ablation_{variant_name}",
                values_a=full_scores,
                values_b=b_values,
                dataset_context=dataset_context,
            )
            results.append(result)
        return results

    def run_friedman_test(
        self,
        model_scores: Dict[str, List[float]],
        context: str = "multi_model",
    ) -> Dict[str, Any]:
        """
        Runs Friedman test across multiple models simultaneously.

        Parameters
        ----------
        model_scores : Dict[str, List[float]]
            Mapping of model name → list of scores (equal length required).

        Returns
        -------
        Dict with Friedman statistic, p-value, and decision.
        """
        names = list(model_scores.keys())
        matrix = np.array([model_scores[n] for n in names])  # (K models, N obs)

        try:
            result = StatisticalTestSuite.friedman_test(
                *[matrix[i] for i in range(len(names))],
                alpha=self.alpha,
            )
            return {
                "test": "friedman",
                "models": names,
                "context": context,
                "statistic": result.statistic,
                "p_value": result.p_value,
                "decision": result.decision,
                "significance": significance_marker(result.p_value),
                "description": result.description,
            }
        except Exception as exc:
            logger.warning(f"[Stats] Friedman test failed: {exc}")
            return {
                "test": "friedman",
                "models": names,
                "context": context,
                "error": str(exc),
            }

    def build_significance_table(
        self,
        comparison_results: List[ComparisonTestResult],
    ) -> List[Dict[str, Any]]:
        """
        Builds a flat significance table suitable for LaTeX/Markdown formatting.

        Returns
        -------
        List[Dict]
            One row per comparison with model names, delta, p-value, marker.
        """
        rows = []
        for r in comparison_results:
            p_t = r.paired_t.p_value if r.paired_t else 1.0
            p_w = r.wilcoxon.p_value if r.wilcoxon else 1.0
            rows.append({
                "Model A": r.model_a,
                "Model B": r.model_b,
                "Metric": r.metric,
                "Mean A": round(r.mean_a, 4),
                "Mean B": round(r.mean_b, 4),
                "Δ (A-B)": round(r.delta, 4),
                "p (t-test)": round(p_t, 5),
                "Sig (t-test)": r.significance_marker_t,
                "p (Wilcoxon)": round(p_w, 5),
                "Sig (Wilcoxon)": r.significance_marker_w,
                "Effect Size": round(r.paired_t.effect_size if r.paired_t else 0.0, 4),
            })
        return rows

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _run_comparison(
        self,
        model_a: str,
        model_b: str,
        values_a: List[float],
        values_b: List[float],
        dataset_context: str,
    ) -> ComparisonTestResult:
        """Runs paired t-test + Wilcoxon for one pair of score lists."""
        a = np.array(values_a, dtype=float)
        b = np.array(values_b, dtype=float)

        # Align lengths
        min_len = min(len(a), len(b))
        a, b = a[:min_len], b[:min_len]

        paired_t = None
        wilcoxon = None

        if min_len >= 2:
            try:
                paired_t = StatisticalTestSuite.paired_t_test(a, b, alpha=self.alpha)
            except Exception as exc:
                logger.debug(f"[Stats] Paired t-test failed for {model_a} vs {model_b}: {exc}")

            try:
                wilcoxon = StatisticalTestSuite.wilcoxon_signed_rank_test(a, b, alpha=self.alpha)
            except Exception as exc:
                logger.debug(f"[Stats] Wilcoxon failed for {model_a} vs {model_b}: {exc}")

        return ComparisonTestResult(
            model_a=model_a,
            model_b=model_b,
            metric=self.metric,
            dataset_context=dataset_context,
            paired_t=paired_t,
            wilcoxon=wilcoxon,
            significance_marker_t=significance_marker(paired_t.p_value) if paired_t else "ns",
            significance_marker_w=significance_marker(wilcoxon.p_value) if wilcoxon else "ns",
            mean_a=float(np.mean(a)) if len(a) > 0 else 0.0,
            mean_b=float(np.mean(b)) if len(b) > 0 else 0.0,
            delta=float(np.mean(a) - np.mean(b)) if len(a) > 0 and len(b) > 0 else 0.0,
        )
