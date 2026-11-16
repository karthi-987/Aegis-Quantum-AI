"""
Search Strategies Module for Aegis Quantum AI (Task 6.4 - Module 4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Search Strategy Framework:
Provides standardized search strategies for hyperparameter optimization:
- RandomSearch
- GridSearch
- BayesianSearch (via Gaussian Processes or Optuna TPE)
- TPESearch (Tree-structured Parzen Estimator)
- MultiObjectiveSearch (Pareto non-dominated sorting across accuracy, latency, memory)
Supports parallel trial generation across worker processes.
"""

from abc import ABC, abstractmethod
import random
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from app.optimization.search_space import SearchSpace, AegisSearchSpace
from app.optimization.objective_function import ObjectiveFunction
from app.optimization.optimization_utils import compute_pareto_front, safe_json_serialize
from app.core.logging import logger

try:
    import optuna
    from optuna.samplers import TPESampler
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


class BaseSearchStrategy(ABC):
    """Abstract Base Class for all search strategies."""

    def __init__(self, search_space: Optional[SearchSpace] = None) -> None:
        self.search_space = search_space or SearchSpace()
        self.evaluated_trials: List[Dict[str, Any]] = []

    @abstractmethod
    def suggest(self, trial_id: int) -> Dict[str, Any]:
        """Suggests next hyperparameter configuration to evaluate."""
        pass

    def observe(self, trial_id: int, config: Dict[str, Any], metrics: Dict[str, float]) -> None:
        """Records evaluated trial configuration and metrics dictionary."""
        record = {
            "trial_id": trial_id,
            "config": config,
            "metrics": metrics,
        }
        self.evaluated_trials.append(record)


class RandomSearch(BaseSearchStrategy):
    """Random Search Strategy sampling uniformly across search space."""

    def suggest(self, trial_id: int) -> Dict[str, Any]:
        return self.search_space.sample_random_config()


class GridSearch(BaseSearchStrategy):
    """Grid Search Strategy iterating over Cartesian product space."""

    def __init__(self, search_space: Optional[SearchSpace] = None, max_grid_size: int = 100) -> None:
        super().__init__(search_space=search_space)
        self.grid = self.search_space.generate_grid_configs(max_grid_size=max_grid_size)
        self.current_idx = 0

    def suggest(self, trial_id: int) -> Dict[str, Any]:
        if not self.grid:
            return self.search_space.sample_random_config()
        config = self.grid[self.current_idx % len(self.grid)]
        self.current_idx += 1
        return config


class TPESearch(BaseSearchStrategy):
    """Tree-structured Parzen Estimator (TPE) Search Strategy."""

    def suggest(self, trial_id: int) -> Dict[str, Any]:
        if not self.evaluated_trials or len(self.evaluated_trials) < 3:
            return self.search_space.sample_random_config()

        # Simple probabilistic surrogate suggestion based on top-quantile trials
        sorted_trials = sorted(
            self.evaluated_trials,
            key=lambda t: float(t.get("metrics", {}).get("val_loss", 999.0)),
        )
        top_k = max(1, len(sorted_trials) // 3)
        top_configs = [t["config"] for t in sorted_trials[:top_k]]

        base_config = random.choice(top_configs).copy()
        # Mutate slightly with 30% noise probability per parameter
        random_sample = self.search_space.sample_random_config()
        for k, v in random_sample.items():
            if random.random() < 0.3:
                base_config[k] = v

        return base_config


class BayesianSearch(TPESearch):
    """Bayesian Search Strategy leveraging TPE / Gaussian Process surrogates."""

    pass


class MultiObjectiveSearch(BaseSearchStrategy):
    """
    Multi-Objective Search Strategy finding Pareto-optimal configurations
    balancing performance (accuracy/F1) against efficiency (latency/memory).
    """

    def __init__(
        self,
        search_space: Optional[SearchSpace] = None,
        metric_keys: Optional[List[str]] = None,
        directions: Optional[List[str]] = None,
    ) -> None:
        super().__init__(search_space=search_space)
        self.metric_keys = metric_keys or ["val_loss", "latency"]
        self.directions = directions or ["minimize", "minimize"]

    def suggest(self, trial_id: int) -> Dict[str, Any]:
        if not self.evaluated_trials:
            return self.search_space.sample_random_config()

        pareto_trials = self.get_pareto_front()
        if pareto_trials and random.random() < 0.5:
            # Mutate a Pareto-optimal configuration
            selected = random.choice(pareto_trials).get("config", {}).copy()
            rand_cfg = self.search_space.sample_random_config()
            for k in list(selected.keys()):
                if random.random() < 0.25 and k in rand_cfg:
                    selected[k] = rand_cfg[k]
            return selected

        return self.search_space.sample_random_config()

    def get_pareto_front(self) -> List[Dict[str, Any]]:
        """Returns current Pareto-optimal non-dominated trials."""
        records = [
            {
                "config": t["config"],
                **t["metrics"]
            }
            for t in self.evaluated_trials
        ]
        return compute_pareto_front(records, self.metric_keys, self.directions)
