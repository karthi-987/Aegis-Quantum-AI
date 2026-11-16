"""
Grid Search Tuner Module for Aegis Quantum AI (Task 5.3).

Executes exhaustive/sampled Cartesian Grid Search hyperparameter optimization.
"""

import time
from typing import Dict, Any, List, Optional
from app.optimization.objective import AegisObjective
from app.optimization.search_space import AegisSearchSpace
from app.optimization.trial_logger import TrialLogger
from app.optimization.optimization_utils import ensure_dir, safe_json_serialize
from app.core.logging import logger


class GridSearchTuner:
    """
    Grid Search Hyperparameter Tuner.

    Generates Cartesian product grid of discrete hyperparameter choices and evaluates each combination.
    """

    def __init__(
        self,
        objective: AegisObjective,
        search_space: Optional[AegisSearchSpace] = None,
        output_dir: str = "results/optimization",
    ) -> None:
        self.objective = objective
        self.search_space = search_space or AegisSearchSpace()
        self.output_dir = ensure_dir(output_dir)

        self.trial_logger = TrialLogger(output_dir=self.output_dir)
        self.results: List[Dict[str, Any]] = []
        self.best_config: Optional[Dict[str, Any]] = None
        self.best_score: float = float("inf") if "loss" in objective.target_metric else float("-inf")

    def run(self, max_trials: int = 10) -> Dict[str, Any]:
        """
        Executes Grid Search tuning over Cartesian product space up to max_trials.

        Parameters
        ----------
        max_trials : int, default=10

        Returns
        -------
        Dict[str, Any]
            Best trial results dictionary.
        """
        grid_configs = self.search_space.generate_grid_configs(max_grid_size=max_trials)
        logger.info(f"[GridSearchTuner] Starting Grid Search optimization ({len(grid_configs)} grid configurations)...")

        for trial_idx, config in enumerate(grid_configs, 1):
            t0 = time.time()
            score = self.objective.evaluate_config(config)
            duration = time.time() - t0

            val_loss = score if "loss" in self.objective.target_metric else 0.0
            val_acc = score if "loss" not in self.objective.target_metric else 0.0

            res = self.trial_logger.log_trial(
                trial_number=trial_idx,
                params=config,
                val_loss=val_loss,
                val_acc=val_acc,
                duration_sec=duration,
            )
            self.results.append(res)

            # Update best score
            if "loss" in self.objective.target_metric:
                if score < self.best_score:
                    self.best_score = score
                    self.best_config = config
            else:
                if score > self.best_score:
                    self.best_score = score
                    self.best_config = config

        logger.info(f"[GridSearchTuner] Completed! Best Score: {self.best_score:.4f}")
        return {
            "best_score": round(self.best_score, 4),
            "best_params": safe_json_serialize(self.best_config),
            "total_trials": len(self.results),
        }
