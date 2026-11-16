"""
Master Tuner Module for Aegis Quantum AI (Task 5.3).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Master Hyperparameter Optimization Orchestrator:
Coordinates algorithm selection (Optuna TPE, Random Search, Grid Search, Hyperband),
executes trial trials against AegisObjective, logs trial history, and exports production reports.
"""

import os
from typing import Dict, Any, Optional
from app.optimization.objective import AegisObjective
from app.optimization.search_space import AegisSearchSpace
from app.optimization.optuna_tuner import OptunaTuner
from app.optimization.random_search import RandomSearchTuner
from app.optimization.grid_search import GridSearchTuner
from app.optimization.hyperband import HyperbandTuner
from app.optimization.optimization_report import OptimizationReportGenerator
from app.optimization.optimization_utils import ensure_dir, safe_json_serialize
from app.core.logging import logger


class AegisHyperparameterTuner:
    """
    Master Aegis Quantum AI Hyperparameter Optimization Orchestrator.

    Routes optimization jobs across Optuna, Random Search, Grid Search, or Hyperband algorithms.
    """

    def __init__(
        self,
        dataset_path: str,
        target_column: str = "label",
        algorithm: str = "optuna",
        search_space: Optional[AegisSearchSpace] = None,
        num_epochs: int = 3,
        target_metric: str = "val_loss",
        output_dir: str = "results/optimization",
        device: str = "cpu",
    ) -> None:
        self.dataset_path = dataset_path
        self.target_column = target_column
        self.algorithm = algorithm.strip().lower()
        self.search_space = search_space or AegisSearchSpace()
        self.output_dir = ensure_dir(output_dir)

        self.objective = AegisObjective(
            dataset_path=dataset_path,
            target_column=target_column,
            num_epochs=num_epochs,
            target_metric=target_metric,
            device=device,
        )

        self._best_trial_res: Dict[str, Any] = {}

    def run(self, n_trials: int = 10, timeout: Optional[float] = None) -> Dict[str, Any]:
        """
        Executes hyperparameter optimization run.

        Parameters
        ----------
        n_trials : int, default=10
        timeout : Optional[float], default=None

        Returns
        -------
        Dict[str, Any]
            Best trial results dictionary.
        """
        logger.info(f"[AegisHyperparameterTuner] Launching tuning pipeline using algorithm '{self.algorithm}'...")

        if self.algorithm == "random":
            tuner = RandomSearchTuner(self.objective, self.search_space, output_dir=self.output_dir)
            res = tuner.run(n_trials=n_trials)
            trial_hist = tuner.results
        elif self.algorithm == "grid":
            tuner = GridSearchTuner(self.objective, self.search_space, output_dir=self.output_dir)
            res = tuner.run(max_trials=n_trials)
            trial_hist = tuner.results
        elif self.algorithm == "hyperband":
            tuner = HyperbandTuner(self.objective, self.search_space, output_dir=self.output_dir)
            res = tuner.run(max_trials=n_trials)
            trial_hist = tuner.results
        else:  # optuna
            tuner = OptunaTuner(self.objective, output_dir=self.output_dir)
            res = tuner.run(n_trials=n_trials, timeout=timeout)
            trial_hist = tuner.trial_logger.trials

        self._best_trial_res = res
        self.export_results(trial_history=trial_hist)
        return res

    def best_trial(self) -> Dict[str, Any]:
        """Returns best trial dictionary."""
        return self._best_trial_res

    def best_parameters(self) -> Dict[str, Any]:
        """Returns optimal hyperparameter configuration dictionary."""
        return self._best_trial_res.get("best_params", {})

    def export_results(self, trial_history: Optional[list] = None) -> Dict[str, str]:
        """Exports optimization_report.json, best_parameters.json, trial_history.csv, optimization_summary.txt."""
        return OptimizationReportGenerator.generate_reports(
            algorithm=self.algorithm,
            best_params=self.best_parameters(),
            best_score=self._best_trial_res.get("best_value", self._best_trial_res.get("best_score", 0.0)),
            trial_history=trial_history or [],
            output_dir=self.output_dir,
        )

    def resume(self, study_name: str) -> Dict[str, Any]:
        """Resumes existing Optuna optimization study."""
        tuner = OptunaTuner(self.objective, study_name=study_name, output_dir=self.output_dir)
        return {
            "study_name": study_name,
            "best_params": tuner.get_best_parameters(),
        }
