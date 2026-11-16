"""
Hyperparameter Optimization Package for Aegis Quantum AI (Tasks 5.3 + 6.4).

Public API surface for the optimization package.
"""

# Task 5.3 legacy modules
from app.optimization.tuner import AegisHyperparameterTuner
from app.optimization.search_space import AegisSearchSpace, SearchSpace, ParameterDomain
from app.optimization.objective_function import AegisObjective, ObjectiveFunction
from app.optimization.optuna_tuner import OptunaTuner
from app.optimization.random_search import RandomSearchTuner
from app.optimization.grid_search import GridSearchTuner
from app.optimization.hyperband import HyperbandTuner
from app.optimization.trial_logger import TrialLogger
from app.optimization.optimization_report import OptimizationReportGenerator
from app.optimization.optimization_utils import (
    set_optimization_seed,
    validate_search_space,
    safe_json_serialize,
    ensure_dir,
    sample_parameter_value,
    compute_statistics,
    compute_pareto_front,
)

# Task 6.4 new modules
from app.optimization.hyperparameter_optimizer import HyperparameterOptimizer
from app.optimization.search_strategies import (
    BaseSearchStrategy,
    RandomSearch,
    GridSearch,
    BayesianSearch,
    TPESearch,
    MultiObjectiveSearch,
)
from app.optimization.pruning import PruningManager
from app.optimization.optimization_history import OptimizationHistory, TrialHistoryRecord
from app.optimization.trial_manager import TrialManager

__all__ = [
    # Task 5.3 exports
    "AegisHyperparameterTuner",
    "AegisSearchSpace",
    "AegisObjective",
    "OptunaTuner",
    "RandomSearchTuner",
    "GridSearchTuner",
    "HyperbandTuner",
    "TrialLogger",
    "OptimizationReportGenerator",
    "set_optimization_seed",
    "validate_search_space",
    "safe_json_serialize",
    "ensure_dir",
    # Task 6.4 exports
    "HyperparameterOptimizer",
    "SearchSpace",
    "ParameterDomain",
    "ObjectiveFunction",
    "BaseSearchStrategy",
    "RandomSearch",
    "GridSearch",
    "BayesianSearch",
    "TPESearch",
    "MultiObjectiveSearch",
    "PruningManager",
    "OptimizationHistory",
    "TrialHistoryRecord",
    "TrialManager",
    "sample_parameter_value",
    "compute_statistics",
    "compute_pareto_front",
]
