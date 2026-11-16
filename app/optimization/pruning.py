"""
Trial Pruning Module for Aegis Quantum AI (Task 6.4 - Module 5).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Early-Stopping & Resource-Aware Trial Pruning:
Implements PruningManager supporting:
- Median pruning
- Successive Halving pruning
- Hyperband pruning
- Early stopping-based pruning
- Resource-aware pruning (time/memory budget thresholding)
"""

from typing import Dict, Any, Optional, List
import time

try:
    import optuna
    from optuna.pruners import MedianPruner, SuccessiveHalvingPruner, HyperbandPruner
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


class PruningManager:
    """
    Trial Pruning Manager supporting multiple early-termination strategies.
    """

    def __init__(
        self,
        strategy: str = "median",
        n_warmup_steps: int = 1,
        min_resource: int = 1,
        reduction_factor: int = 3,
        patience: int = 3,
        max_duration_sec: float = 300.0,
        max_memory_mb: float = 8000.0,
    ) -> None:
        self.strategy = strategy.lower().strip()
        self.n_warmup_steps = n_warmup_steps
        self.min_resource = min_resource
        self.reduction_factor = reduction_factor
        self.patience = patience
        self.max_duration_sec = max_duration_sec
        self.max_memory_mb = max_memory_mb

        self.intermediate_values: Dict[int, List[float]] = {}
        self.trial_start_times: Dict[int, float] = {}

    def get_optuna_pruner(self) -> Any:
        """Returns Optuna pruner object based on selected strategy."""
        if not HAS_OPTUNA:
            return None

        if self.strategy in ("halving", "successive_halving"):
            return SuccessiveHalvingPruner(
                min_resource=self.min_resource,
                reduction_factor=self.reduction_factor,
                min_early_stopping_rate=0,
            )
        elif self.strategy == "hyperband":
            return HyperbandPruner(
                min_resource=self.min_resource,
                reduction_factor=self.reduction_factor,
            )
        else:  # median (default)
            return MedianPruner(n_warmup_steps=self.n_warmup_steps)

    def start_trial(self, trial_id: int) -> None:
        """Registers start of a trial execution for duration monitoring."""
        self.trial_start_times[trial_id] = time.time()
        self.intermediate_values[trial_id] = []

    def should_prune(
        self,
        trial_id: int,
        epoch: int,
        current_score: float,
        current_memory_mb: Optional[float] = None,
        direction: str = "minimize",
    ) -> bool:
        """
        Determines whether a trial should be pruned based on intermediate results,
        resource bounds, or early stopping rules.
        """
        # Resource-aware pruning
        if trial_id in self.trial_start_times:
            elapsed = time.time() - self.trial_start_times[trial_id]
            if elapsed > self.max_duration_sec:
                return True

        if current_memory_mb is not None and current_memory_mb > self.max_memory_mb:
            return True

        # Warmup steps check
        if epoch < self.n_warmup_steps:
            if trial_id in self.intermediate_values:
                self.intermediate_values[trial_id].append(current_score)
            return False

        if trial_id in self.intermediate_values:
            history = self.intermediate_values[trial_id]
            history.append(current_score)

            # Early stopping pruning: no improvement in patience steps
            if len(history) > self.patience:
                recent = history[-self.patience:]
                if direction == "minimize":
                    if all(recent[i] >= recent[0] for i in range(1, len(recent))):
                        return True
                else:
                    if all(recent[i] <= recent[0] for i in range(1, len(recent))):
                        return True

            # Median pruning strategy
            if self.strategy == "median" and len(self.intermediate_values) > 1:
                step_scores = [
                    vals[epoch] for tid, vals in self.intermediate_values.items()
                    if len(vals) > epoch and tid != trial_id
                ]
                if step_scores:
                    median_val = float(sum(step_scores) / len(step_scores))
                    if direction == "minimize" and current_score > median_val:
                        return True
                    elif direction == "maximize" and current_score < median_val:
                        return True

        return False
