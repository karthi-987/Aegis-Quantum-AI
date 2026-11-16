"""
Evaluation Package for Aegis Quantum AI (Tasks 4.6 + 6.5).

Public API surface for the evaluation package.
"""

# Task 4.6 legacy modules
from app.evaluation.evaluator import AegisEvaluator, EvaluationResults, EvaluationEngine
from app.evaluation.metrics import EvaluationMetricsCalculator, MetricsCalculator
from app.evaluation.confusion_matrix import ConfusionMatrixAnalyzer
from app.evaluation.roc_analysis import ROCAnalyzer
from app.evaluation.calibration import CalibrationAnalyzer
from app.evaluation.prediction_analyzer import PredictionAnalyzer
from app.evaluation.report_generator import EvaluationReportGenerator as LegacyReportGenerator
from app.evaluation.evaluation_report import EvaluationReportGenerator
from app.evaluation.evaluation_utils import (
    safe_divide,
    ensure_dir,
    validate_probabilities,
    validate_predictions_and_targets,
    calculate_entropy,
    get_evaluation_device,
    bootstrap_sampling,
    aggregate_metrics,
    normalize_scores,
    rank_scores,
    result_serialization,
)

# Task 6.5 new modules
from app.evaluation.statistical_tests import StatisticalTestSuite, StatisticalTestResult
from app.evaluation.cross_validation import CrossValidationEngine
from app.evaluation.confidence_intervals import ConfidenceIntervalCalculator, ConfidenceInterval
from app.evaluation.model_comparison import ModelComparisonFramework
from app.evaluation.ablation_study import AblationStudyFramework

__all__ = [
    # Task 4.6 exports
    "AegisEvaluator",
    "EvaluationResults",
    "EvaluationMetricsCalculator",
    "ConfusionMatrixAnalyzer",
    "ROCAnalyzer",
    "CalibrationAnalyzer",
    "PredictionAnalyzer",
    "safe_divide",
    "validate_probabilities",
    "validate_predictions_and_targets",
    "calculate_entropy",
    "get_evaluation_device",
    # Task 6.5 exports
    "EvaluationEngine",
    "MetricsCalculator",
    "StatisticalTestSuite",
    "StatisticalTestResult",
    "CrossValidationEngine",
    "ConfidenceIntervalCalculator",
    "ConfidenceInterval",
    "ModelComparisonFramework",
    "AblationStudyFramework",
    "EvaluationReportGenerator",
    "bootstrap_sampling",
    "aggregate_metrics",
    "normalize_scores",
    "rank_scores",
    "result_serialization",
]
