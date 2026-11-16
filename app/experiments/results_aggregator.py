"""
Results Aggregator for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Collects all per-experiment CVResult, AblationResult, and BaselineResult objects
into a single structured master results dictionary. Computes cross-dataset
aggregate statistics (mean, std, min, max) for each model. Produces the flat
data structures consumed by the LaTeX table and figure generators.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from app.experiments.cross_validation_runner import CVResult
from app.experiments.ablation_runner import AblationResult
from app.experiments.baseline_runner import BaselineResult
from app.core.logging import logger

# Primary metrics for aggregation and reporting
PRIMARY_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "f1_weighted",
    "precision_macro",
    "recall_macro",
    "roc_auc",
    "pr_auc",
    "mcc",
    "cohen_kappa",
    "sensitivity",
    "specificity",
]


@dataclass
class AggregatedResults:
    """
    Master results container for the full experimental campaign.

    Structure:
        cv_results[dataset][preset][seed_idx]  → CVResult
        ablation_results[dataset][variant]     → AblationResult
        baseline_results[dataset][baseline]    → BaselineResult
        summary_table                          → List[Dict] (for LaTeX)
        cross_dataset_means[preset][metric]    → float
    """

    # Raw results
    cv_results: Dict[str, Dict[str, List[CVResult]]] = field(default_factory=dict)
    ablation_results: Dict[str, List[AblationResult]] = field(default_factory=dict)
    baseline_results: Dict[str, List[BaselineResult]] = field(default_factory=dict)

    # Aggregated tables
    summary_table: List[Dict[str, Any]] = field(default_factory=list)
    ablation_table: List[Dict[str, Any]] = field(default_factory=list)
    baseline_table: List[Dict[str, Any]] = field(default_factory=list)
    cross_dataset_table: List[Dict[str, Any]] = field(default_factory=list)

    # Score lists for statistical tests (model_name → [scores_per_seed_fold])
    aegis_score_lists: Dict[str, List[float]] = field(default_factory=dict)
    baseline_score_lists: Dict[str, List[float]] = field(default_factory=dict)

    # Metadata
    datasets: List[str] = field(default_factory=list)
    presets: List[str] = field(default_factory=list)
    metric: str = "f1_macro"

    def to_dict(self) -> Dict[str, Any]:
        """Returns JSON-serialisable summary (raw results excluded for brevity)."""
        return {
            "datasets": self.datasets,
            "presets": self.presets,
            "primary_metric": self.metric,
            "summary_table": self.summary_table,
            "ablation_table": self.ablation_table,
            "baseline_table": self.baseline_table,
            "cross_dataset_table": self.cross_dataset_table,
        }


class CampaignResultsAggregator:
    """
    Aggregates all campaign results into structured tables and score lists.

    Parameters
    ----------
    primary_metric : str
        Metric used for primary comparisons (default 'f1_macro').
    """

    def __init__(self, primary_metric: str = "f1_macro") -> None:
        self.metric = primary_metric

    def aggregate(
        self,
        cv_results: Dict[str, Dict[str, List[CVResult]]],
        ablation_results: Dict[str, List[AblationResult]],
        baseline_results: Dict[str, List[BaselineResult]],
    ) -> AggregatedResults:
        """
        Builds the complete AggregatedResults from all campaign outputs.

        Parameters
        ----------
        cv_results : Dict[dataset → Dict[preset → List[CVResult]]]
        ablation_results : Dict[dataset → List[AblationResult]]
        baseline_results : Dict[dataset → List[BaselineResult]]

        Returns
        -------
        AggregatedResults
        """
        datasets = list(cv_results.keys())
        presets = []
        if datasets:
            presets = list(cv_results[datasets[0]].keys())

        agg = AggregatedResults(
            cv_results=cv_results,
            ablation_results=ablation_results,
            baseline_results=baseline_results,
            datasets=datasets,
            presets=presets,
            metric=self.metric,
        )

        agg.summary_table = self._build_summary_table(cv_results, datasets, presets)
        agg.ablation_table = self._build_ablation_table(ablation_results)
        agg.baseline_table = self._build_baseline_table(baseline_results)
        agg.cross_dataset_table = self._build_cross_dataset_table(cv_results, presets)
        agg.aegis_score_lists = self._extract_aegis_scores(cv_results)
        agg.baseline_score_lists = self._extract_baseline_scores(baseline_results)

        logger.info(
            f"[Aggregator] Aggregated {len(agg.summary_table)} experiment rows, "
            f"{len(agg.ablation_table)} ablation rows, "
            f"{len(agg.baseline_table)} baseline rows."
        )

        return agg

    # ------------------------------------------------------------------
    # Table builders
    # ------------------------------------------------------------------

    def _build_summary_table(
        self,
        cv_results: Dict[str, Dict[str, List[CVResult]]],
        datasets: List[str],
        presets: List[str],
    ) -> List[Dict[str, Any]]:
        """Builds main results table: one row per (dataset, preset)."""
        rows = []
        for ds in datasets:
            for preset in presets:
                seed_cv_list = cv_results.get(ds, {}).get(preset, [])
                if not seed_cv_list:
                    continue

                # Aggregate across seeds
                metric_values = {m: [] for m in PRIMARY_METRICS}
                train_times = []
                infer_times = []
                throughputs = []

                for cv in seed_cv_list:
                    for m in PRIMARY_METRICS:
                        v = cv.mean_metrics.get(m)
                        if v is not None:
                            metric_values[m].append(v)
                    # Training and inference from fold results
                    for fr in cv.fold_results:
                        if fr.success:
                            train_times.append(fr.training_time_sec)
                            infer_times.append(fr.inference_time_ms)
                            throughputs.append(fr.throughput_samples_per_sec)

                row: Dict[str, Any] = {
                    "dataset": ds,
                    "preset": preset,
                    "n_seeds": len(seed_cv_list),
                }

                for m in PRIMARY_METRICS:
                    vals = metric_values[m]
                    if vals:
                        row[f"{m}_mean"] = round(float(np.mean(vals)), 4)
                        row[f"{m}_std"] = round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 4)
                    else:
                        row[f"{m}_mean"] = None
                        row[f"{m}_std"] = None

                row["train_time_sec_mean"] = round(float(np.mean(train_times)), 2) if train_times else None
                row["infer_time_ms_mean"] = round(float(np.mean(infer_times)), 4) if infer_times else None
                row["throughput_mean"] = round(float(np.mean(throughputs)), 1) if throughputs else None

                rows.append(row)

        return rows

    def _build_ablation_table(
        self,
        ablation_results: Dict[str, List[AblationResult]],
    ) -> List[Dict[str, Any]]:
        """Builds ablation study table: one row per (dataset, variant)."""
        rows = []
        for ds, variant_list in ablation_results.items():
            for ab in variant_list:
                row: Dict[str, Any] = {
                    "dataset": ds,
                    "variant": ab.variant,
                    "description": ab.description,
                    "preset": ab.preset_name,
                    "seed": ab.seed,
                    "success": ab.success,
                    "train_time_sec": ab.training_time_sec,
                    "model_params": ab.model_params,
                    "n_epochs_run": ab.n_epochs_run,
                }
                for m in PRIMARY_METRICS:
                    row[m] = round(ab.metrics.get(m, 0.0), 4) if ab.success else None
                rows.append(row)
        return rows

    def _build_baseline_table(
        self,
        baseline_results: Dict[str, List[BaselineResult]],
    ) -> List[Dict[str, Any]]:
        """Builds baseline comparison table: one row per (dataset, baseline)."""
        rows = []
        for ds, bl_list in baseline_results.items():
            for bl in bl_list:
                row: Dict[str, Any] = {
                    "dataset": ds,
                    "baseline": bl.baseline_name,
                    "description": bl.description,
                    "seed": bl.seed,
                    "success": bl.success,
                    "train_time_sec": round(bl.training_time_sec, 3),
                    "infer_time_ms": round(bl.inference_time_ms, 4),
                    "throughput": round(bl.throughput_samples_per_sec, 1),
                }
                for m in PRIMARY_METRICS:
                    row[m] = round(bl.metrics.get(m, 0.0), 4) if bl.success else None
                rows.append(row)
        return rows

    def _build_cross_dataset_table(
        self,
        cv_results: Dict[str, Dict[str, List[CVResult]]],
        presets: List[str],
    ) -> List[Dict[str, Any]]:
        """Builds cross-dataset mean performance table: one row per preset."""
        rows = []
        for preset in presets:
            row: Dict[str, Any] = {"preset": preset}
            metric_all: Dict[str, List[float]] = {m: [] for m in PRIMARY_METRICS}

            for ds, preset_dict in cv_results.items():
                seed_list = preset_dict.get(preset, [])
                for cv in seed_list:
                    for m in PRIMARY_METRICS:
                        v = cv.mean_metrics.get(m)
                        if v is not None:
                            metric_all[m].append(v)

            for m in PRIMARY_METRICS:
                vals = metric_all[m]
                if vals:
                    row[f"{m}_cross_mean"] = round(float(np.mean(vals)), 4)
                    row[f"{m}_cross_std"] = round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 4)
                else:
                    row[f"{m}_cross_mean"] = None
                    row[f"{m}_cross_std"] = None

            rows.append(row)
        return rows

    # ------------------------------------------------------------------
    # Score list extractors (for statistical tests)
    # ------------------------------------------------------------------

    def _extract_aegis_scores(
        self,
        cv_results: Dict[str, Dict[str, List[CVResult]]],
    ) -> Dict[str, List[float]]:
        """Extracts flat per-seed metric scores for each Aegis preset."""
        scores: Dict[str, List[float]] = {}
        for ds, preset_dict in cv_results.items():
            for preset, seed_list in preset_dict.items():
                key = f"Aegis_{preset.capitalize()}"
                if key not in scores:
                    scores[key] = []
                for cv in seed_list:
                    v = cv.mean_metrics.get(self.metric)
                    if v is not None:
                        scores[key].append(v)
        return scores

    def _extract_baseline_scores(
        self,
        baseline_results: Dict[str, List[BaselineResult]],
    ) -> Dict[str, List[float]]:
        """Extracts flat metric scores for each baseline across datasets."""
        scores: Dict[str, List[float]] = {}
        for ds, bl_list in baseline_results.items():
            for bl in bl_list:
                if not bl.success:
                    continue
                key = bl.baseline_name
                if key not in scores:
                    scores[key] = []
                v = bl.metrics.get(self.metric)
                if v is not None:
                    scores[key].append(v)
        return scores
