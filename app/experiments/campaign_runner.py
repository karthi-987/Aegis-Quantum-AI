"""
Campaign Runner (Orchestrator) for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
The top-level orchestrator that executes the complete Task 8.1 experimental
training campaign in a single call. Wires together all sub-campaign modules:

  1. Dataset generation / loading
  2. Model preset instantiation
  3. Stratified K-Fold cross-validation (per dataset × preset × seed)
  4. Ablation study
  5. Baseline comparison
  6. Statistical analysis
  7. LaTeX table generation
  8. Publication figure generation
  9. Campaign report generation

Usage
-----
  from app.experiments.campaign_runner import CampaignRunner
  from app.experiments.campaign_config import CampaignConfig

  # Fast smoke-test
  runner = CampaignRunner()
  results = runner.run(CampaignConfig.fast())

  # Full campaign
  runner = CampaignRunner()
  results = runner.run(CampaignConfig(run_large_models=True))
"""

import json
import os
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.experiments.campaign_config import CampaignConfig
from app.experiments.dataset_loader import CybersecurityDatasetLoader
from app.experiments.model_presets import ModelPresetRegistry
from app.experiments.experiment_runner import SingleExperimentRunner
from app.experiments.cross_validation_runner import StratifiedKFoldRunner, CVResult
from app.experiments.ablation_runner import AblationStudyRunner, AblationResult
from app.experiments.baseline_runner import BaselineModelRunner, BaselineResult
from app.experiments.statistical_analysis import CampaignStatisticalAnalyzer
from app.experiments.results_aggregator import CampaignResultsAggregator
from app.experiments.latex_table_generator import LaTeXTableGenerator
from app.experiments.figure_generator import CampaignFigureGenerator
from app.experiments.campaign_report import CampaignReportGenerator
from app.core.logging import logger


class CampaignRunner:
    """
    Full Experimental Campaign Orchestrator — Task 8.1.

    Executes the complete AI lifecycle:
    Dataset → Training (CV) → Ablation → Baselines → Stats → Reports → Figures

    Parameters
    ----------
    output_root : str
        Root directory for all campaign outputs.
    """

    def __init__(self, output_root: Optional[str] = None) -> None:
        self.output_root = output_root  # overridden by CampaignConfig if None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, config: CampaignConfig) -> Dict[str, Any]:
        """
        Executes the complete experimental campaign.

        Parameters
        ----------
        config : CampaignConfig
            Full campaign configuration.

        Returns
        -------
        Dict[str, Any]
            Campaign results dictionary containing:
            - 'cv_results'        : raw CVResult objects
            - 'ablation_results'  : AblationResult objects
            - 'baseline_results'  : BaselineResult objects
            - 'aggregated'        : AggregatedResults
            - 'report_paths'      : file paths to all reports
            - 'figure_paths'      : file paths to all figures
            - 'latex_paths'       : file paths to LaTeX tables
            - 'config'            : campaign config dict
            - 'total_time_sec'    : wall-clock time
            - 'success'           : bool
        """
        t_campaign_start = time.time()
        output_dir = self.output_root or config.output_dir

        logger.info("=" * 70)
        logger.info("  AEGIS QUANTUM AI — TASK 8.1 EXPERIMENTAL CAMPAIGN")
        logger.info("=" * 70)
        logger.info(f"  Output directory : {output_dir}")
        logger.info(f"  Datasets         : {config.datasets}")
        logger.info(f"  Model presets    : {config.active_presets}")
        logger.info(f"  Seeds            : {config.active_seeds}")
        logger.info(f"  K-Folds          : {config.active_n_folds}")
        logger.info(f"  Fast mode        : {config.fast_mode}")
        logger.info("=" * 70)

        # --- Component setup ---
        loader = CybersecurityDatasetLoader(cache_dir=os.path.join(output_dir, "cache"))
        preset_registry = ModelPresetRegistry()
        exp_runner = SingleExperimentRunner(device=config.device)
        cv_runner = StratifiedKFoldRunner(
            dataset_loader=loader,
            experiment_runner=exp_runner,
            n_folds=config.active_n_folds,
        )

        cv_results: Dict[str, Dict[str, List[CVResult]]] = {}
        ablation_results: Dict[str, List[AblationResult]] = {}
        baseline_results: Dict[str, List[BaselineResult]] = {}

        # ---------------------------------------------------------------
        # Phase 1 — Cross-Validation Training
        # ---------------------------------------------------------------
        logger.info("\n--- Phase 1: Cross-Validation Training ---\n")
        cv_results = self._run_cv_phase(config, cv_runner, preset_registry)

        # ---------------------------------------------------------------
        # Phase 2 — Ablation Study
        # ---------------------------------------------------------------
        if config.run_ablation:
            logger.info("\n--- Phase 2: Ablation Study ---\n")
            ablation_results = self._run_ablation_phase(config, loader, preset_registry)

        # ---------------------------------------------------------------
        # Phase 3 — Baseline Comparison
        # ---------------------------------------------------------------
        if config.run_baselines:
            logger.info("\n--- Phase 3: Baseline Comparison ---\n")
            baseline_results = self._run_baseline_phase(config, loader)

        # ---------------------------------------------------------------
        # Phase 4 — Results Aggregation
        # ---------------------------------------------------------------
        logger.info("\n--- Phase 4: Results Aggregation ---\n")
        aggregator = CampaignResultsAggregator(primary_metric="f1_macro")
        agg = aggregator.aggregate(cv_results, ablation_results, baseline_results)

        # ---------------------------------------------------------------
        # Phase 5 — Statistical Analysis
        # ---------------------------------------------------------------
        significance_rows = []
        if config.run_statistical_analysis:
            logger.info("\n--- Phase 5: Statistical Analysis ---\n")
            significance_rows = self._run_stats_phase(agg)

        # ---------------------------------------------------------------
        # Phase 6 — LaTeX Tables
        # ---------------------------------------------------------------
        logger.info("\n--- Phase 6: LaTeX Table Generation ---\n")
        latex_dir = os.path.join(output_dir, "latex")
        latex_gen = LaTeXTableGenerator(output_dir=latex_dir)
        latex_paths = latex_gen.generate_all(
            summary_table=agg.summary_table,
            ablation_table=agg.ablation_table,
            baseline_table=agg.baseline_table,
            significance_rows=significance_rows,
        )

        # ---------------------------------------------------------------
        # Phase 7 — Publication Figures
        # ---------------------------------------------------------------
        logger.info("\n--- Phase 7: Figure Generation ---\n")
        fig_dir = os.path.join(output_dir, "figures")
        fig_gen = CampaignFigureGenerator(output_dir=fig_dir)
        figure_paths = fig_gen.generate_all(
            summary_table=agg.summary_table,
            ablation_table=agg.ablation_table,
            baseline_table=agg.baseline_table,
            cv_results=cv_results,
            significance_rows=significance_rows,
        )

        # ---------------------------------------------------------------
        # Phase 8 — Report Generation
        # ---------------------------------------------------------------
        logger.info("\n--- Phase 8: Report Generation ---\n")
        report_gen = CampaignReportGenerator(output_dir=output_dir)
        report_paths = report_gen.generate_all(
            agg=agg,
            figure_paths=figure_paths,
            latex_paths=latex_paths,
            campaign_config=config,
        )

        total_time = time.time() - t_campaign_start

        # Final summary
        logger.info("\n" + "=" * 70)
        logger.info("  CAMPAIGN COMPLETE")
        logger.info("=" * 70)
        logger.info(f"  Total time   : {total_time:.1f}s ({total_time/60:.1f} min)")
        logger.info(f"  Experiments  : {len(agg.summary_table)}")
        logger.info(f"  Reports      : {list(report_paths.values())}")
        logger.info("=" * 70 + "\n")

        return {
            "cv_results": cv_results,
            "ablation_results": ablation_results,
            "baseline_results": baseline_results,
            "aggregated": agg,
            "report_paths": report_paths,
            "figure_paths": figure_paths,
            "latex_paths": latex_paths,
            "significance_rows": significance_rows,
            "config": config.to_dict(),
            "total_time_sec": round(total_time, 2),
            "success": True,
        }

    # ------------------------------------------------------------------
    # Phase implementations
    # ------------------------------------------------------------------

    def _run_cv_phase(
        self,
        config: CampaignConfig,
        cv_runner: StratifiedKFoldRunner,
        preset_registry: ModelPresetRegistry,
    ) -> Dict[str, Dict[str, List[CVResult]]]:
        """Runs K-fold CV for all (dataset × preset × seed) combinations."""
        results: Dict[str, Dict[str, List[CVResult]]] = {}

        for dataset in config.datasets:
            results[dataset] = {}
            for preset in config.active_presets:
                results[dataset][preset] = []
                model_config = preset_registry.get(
                    preset,
                    num_classes=config.num_classes,
                    input_dim=config.input_dim,
                )
                for seed in config.active_seeds:
                    try:
                        cv_result = cv_runner.run(
                            config=model_config,
                            dataset_name=dataset,
                            preset_name=preset,
                            seed=seed,
                            n_samples=config.active_n_samples,
                            max_epochs=config.max_epochs,
                            batch_size=config.batch_size,
                            learning_rate=config.learning_rate,
                            weight_decay=config.weight_decay,
                            early_stopping_patience=config.early_stopping_patience,
                        )
                        results[dataset][preset].append(cv_result)
                    except Exception as exc:
                        logger.error(
                            f"[Campaign] CV failed: {dataset}/{preset}/seed{seed}: {exc}"
                        )
                        logger.debug(traceback.format_exc())

        return results

    def _run_ablation_phase(
        self,
        config: CampaignConfig,
        loader: CybersecurityDatasetLoader,
        preset_registry: ModelPresetRegistry,
    ) -> Dict[str, List[AblationResult]]:
        """Runs ablation study on the designated ablation dataset."""
        results: Dict[str, List[AblationResult]] = {}
        dataset = config.ablation_dataset

        try:
            # Load data for ablation dataset
            data = loader.load(
                dataset,
                n_samples=config.active_n_samples,
                random_state=config.active_seeds[0],
            )

            # Use 'base' preset for ablation (or first available)
            preset = "base" if "base" in config.active_presets else config.active_presets[0]
            model_config = preset_registry.get(
                preset,
                num_classes=config.num_classes,
                input_dim=config.input_dim,
            )

            ab_runner = AblationStudyRunner(device=config.device)
            ab_results = ab_runner.run_all(
                config=model_config,
                X_train=data["X_train"],
                y_train=data["y_train"],
                X_test=data["X_test"],
                y_test=data["y_test"],
                dataset_name=dataset,
                preset_name=preset,
                seed=config.active_seeds[0],
                max_epochs=config.max_epochs,
                batch_size=config.batch_size,
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
                early_stopping_patience=config.early_stopping_patience,
            )
            results[dataset] = ab_results

        except Exception as exc:
            logger.error(f"[Campaign] Ablation phase failed: {exc}")
            logger.debug(traceback.format_exc())
            results[dataset] = []

        return results

    def _run_baseline_phase(
        self,
        config: CampaignConfig,
        loader: CybersecurityDatasetLoader,
    ) -> Dict[str, List[BaselineResult]]:
        """Runs all baseline classifiers on all datasets."""
        results: Dict[str, List[BaselineResult]] = {}

        for dataset in config.datasets:
            try:
                data = loader.load(
                    dataset,
                    n_samples=config.active_n_samples,
                    random_state=config.active_seeds[0],
                )
                bl_runner = BaselineModelRunner(random_state=config.active_seeds[0])
                bl_results = bl_runner.run_all(
                    X_train=data["X_train"],
                    y_train=data["y_train"],
                    X_test=data["X_test"],
                    y_test=data["y_test"],
                    dataset_name=dataset,
                    num_classes=config.num_classes,
                )
                results[dataset] = bl_results

            except Exception as exc:
                logger.error(f"[Campaign] Baseline phase failed for {dataset}: {exc}")
                logger.debug(traceback.format_exc())
                results[dataset] = []

        return results

    def _run_stats_phase(self, agg) -> List[Dict[str, Any]]:
        """Runs pairwise statistical tests between Aegis and baselines."""
        try:
            analyzer = CampaignStatisticalAnalyzer(alpha=0.05, metric="f1_macro")
            comparison_results = analyzer.compare_aegis_vs_baselines(
                aegis_scores=agg.aegis_score_lists,
                baseline_scores=agg.baseline_score_lists,
                dataset_context="all_datasets",
            )
            sig_table = analyzer.build_significance_table(comparison_results)
            return sig_table
        except Exception as exc:
            logger.error(f"[Campaign] Statistical analysis failed: {exc}")
            return []
