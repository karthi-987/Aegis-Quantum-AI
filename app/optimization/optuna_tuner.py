"""
Optuna Tuner Module for Aegis Quantum AI (Task 5.3).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Bayesian Optimization with Optuna & Pruning:
Optuna uses Tree-structured Parzen Estimator (TPE) Bayesian optimization to sample promising hyperparameter regions,
while MedianPruner/HyperbandPruner early-terminates unpromising trial trajectories.
Persists study state to SQLite database study.db for checkpoint recovery and resumption.
"""

import os
import time
from typing import Dict, Any, Optional
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner, HyperbandPruner

from app.optimization.objective import AegisObjective
from app.optimization.trial_logger import TrialLogger
from app.optimization.optimization_utils import ensure_dir, safe_json_serialize
from app.core.logging import logger


class OptunaTuner:
    """
    Optuna Bayesian Hyperparameter Tuner.

    Manages TPE Bayesian optimization studies, trial pruning, SQLite persistence, and best parameter extraction.
    """

    def __init__(
        self,
        objective: AegisObjective,
        study_name: str = "aegis_study",
        storage_db: Optional[str] = None,
        pruner_type: str = "median",
        output_dir: str = "results/optimization",
    ) -> None:
        self.objective = objective
        self.study_name = study_name
        self.output_dir = ensure_dir(output_dir)

        if storage_db is None or storage_db == "default":
            db_path = os.path.join(self.output_dir, "study.db")
            storage_db = f"sqlite:///{os.path.abspath(db_path)}"
        elif storage_db in ("memory", "in_memory", ":memory:"):
            storage_db = "sqlite:///:memory:"

        self.storage_db = storage_db

        direction = "minimize" if "loss" in objective.target_metric else "maximize"

        if pruner_type == "hyperband":
            pruner = HyperbandPruner()
        else:
            pruner = MedianPruner(n_warmup_steps=1)

        sampler = TPESampler(seed=42)

        self.study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage_db,
            direction=direction,
            sampler=sampler,
            pruner=pruner,
            load_if_exists=True,
        )
        self.trial_logger = TrialLogger(output_dir=self.output_dir)

    def run(self, n_trials: int = 10, timeout: Optional[float] = None) -> Dict[str, Any]:
        """
        Executes Optuna optimization study for n_trials.

        Parameters
        ----------
        n_trials : int, default=10
        timeout : Optional[float], default=None

        Returns
        -------
        Dict[str, Any]
            Best trial metadata.
        """
        logger.info(f"[OptunaTuner] Starting Bayesian optimization study '{self.study_name}' ({n_trials} trials)...")

        def wrapper_objective(trial: optuna.Trial) -> float:
            t0 = time.time()
            try:
                score = self.objective(trial)
                duration = time.time() - t0
                val_loss = score if "loss" in self.objective.target_metric else 0.0
                val_acc = score if "loss" not in self.objective.target_metric else 0.0

                self.trial_logger.log_trial(
                    trial_number=trial.number,
                    params=trial.params,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    duration_sec=duration,
                    status="COMPLETE",
                )
                return score
            except optuna.TrialPruned:
                duration = time.time() - t0
                self.trial_logger.log_trial(
                    trial_number=trial.number,
                    params=trial.params,
                    val_loss=999.0,
                    duration_sec=duration,
                    status="PRUNED",
                )
                raise

        self.study.optimize(wrapper_objective, n_trials=n_trials, timeout=timeout)

        best = self.study.best_trial
        logger.info(
            f"[OptunaTuner] Completed study! Best trial #{best.number} | "
            f"Best Score: {best.value:.4f} | Best Params: {best.params}"
        )

        return {
            "best_trial_number": best.number,
            "best_value": round(float(best.value), 4),
            "best_params": safe_json_serialize(best.params),
        }

    def get_best_parameters(self) -> Dict[str, Any]:
        """Returns best hyperparameter configuration dictionary."""
        return safe_json_serialize(self.study.best_params)
