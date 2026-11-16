"""
Hyperband Tuner Module for Aegis Quantum AI (Task 5.3).

Implements Successive Halving resource allocation and early pruning for fast hyperparameter search.
"""

import time
from typing import Dict, Any, List, Optional
from app.optimization.objective import AegisObjective
from app.optimization.search_space import AegisSearchSpace
from app.optimization.trial_logger import TrialLogger
from app.optimization.optimization_utils import ensure_dir, safe_json_serialize
from app.core.logging import logger


class HyperbandTuner:
    """
    Hyperband Hyperparameter Tuner.

    Executes Successive Halving resource allocation across hyperparameter brackets.
    """

    def __init__(
        self,
        objective: AegisObjective,
        search_space: Optional[AegisSearchSpace] = None,
        output_dir: str = "results/optimization",
        eta: int = 3,
    ) -> None:
        self.objective = objective
        self.search_space = search_space or AegisSearchSpace()
        self.output_dir = ensure_dir(output_dir)
        self.eta = eta

        self.trial_logger = TrialLogger(output_dir=self.output_dir)
        self.results: List[Dict[str, Any]] = []
        self.best_config: Optional[Dict[str, Any]] = None
        self.best_score: float = float("inf") if "loss" in objective.target_metric else float("-inf")

    def run(self, max_trials: int = 9) -> Dict[str, Any]:
        """
        Executes Hyperband Successive Halving optimization.

        Parameters
        ----------
        max_trials : int, default=9

        Returns
        -------
        Dict[str, Any]
            Best trial results dictionary.
        """
        logger.info(f"[HyperbandTuner] Starting Hyperband Successive Halving ({max_trials} initial configs)...")

        # 1. Sample initial random configurations
        configs = [self.search_space.sample_random_config() for _ in range(max_trials)]
        trial_counter = 1

        # Rungs / Brackets (increasing epochs, decreasing active configs)
        num_configs = len(configs)
        epochs_per_rung = [1, 2, 4]

        for rung_idx, num_epochs in enumerate(epochs_per_rung):
            logger.info(f"[HyperbandTuner] Rung {rung_idx + 1}/{len(epochs_per_rung)}: Evaluating {num_configs} configs for {num_epochs} epoch(s)...")

            scored_configs = []

            for config in configs[:num_configs]:
                t0 = time.time()
                # Create temporary objective with specified num_epochs for this rung
                temp_obj = AegisObjective(
                    dataset_path=self.objective.dataset_path,
                    target_column=self.objective.target_column,
                    num_epochs=num_epochs,
                    target_metric=self.objective.target_metric,
                    direction=self.objective.direction,
                    device=self.objective.device,
                )

                score = temp_obj.evaluate_config(config)
                duration = time.time() - t0

                val_loss = score if "loss" in self.objective.target_metric else 0.0
                val_acc = score if "loss" not in self.objective.target_metric else 0.0

                res = self.trial_logger.log_trial(
                    trial_number=trial_counter,
                    params=config,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    duration_sec=duration,
                )
                self.results.append(res)
                trial_counter += 1

                scored_configs.append((score, config))

                # Update global best score
                if "loss" in self.objective.target_metric:
                    if score < self.best_score:
                        self.best_score = score
                        self.best_config = config
                else:
                    if score > self.best_score:
                        self.best_score = score
                        self.best_config = config

            # Successive Halving: Keep top 1/eta configs for next rung
            reverse_sort = "loss" not in self.objective.target_metric
            scored_configs.sort(key=lambda item: item[0], reverse=reverse_sort)

            num_configs = max(1, num_configs // self.eta)
            configs = [item[1] for item in scored_configs[:num_configs]]

        logger.info(f"[HyperbandTuner] Completed! Best Score: {self.best_score:.4f}")
        return {
            "best_score": round(self.best_score, 4),
            "best_params": safe_json_serialize(self.best_config),
            "total_trials": len(self.results),
        }
