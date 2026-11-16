"""
Explainable AI (XAI) Package for Aegis Quantum AI (Task 7.1 Foundation).

Provides Aegis Explainability Engine Foundation:
- XAIConfig, ExplanationResult, FeatureMetadata, ExplanationRegistry, ExplanationEngine
- ExplanationCache, ExplanationValidator, ExplanationSerializer, ExplanationStatistics
- ExplanationComparator, VisualizationMetadata, ExplanationLogger, ExplanationPipeline

Plus 100% Backward-Compatible Legacy Exports:
- AegisExplainer, AegisExplainabilityEngine, AegisSHAPExplainer, AegisLIMEExplainer
- GradientSaliencyAnalyzer, FeatureImportanceAnalyzer, AttentionVisualizer, QuantumImportanceAnalyzer
- ExplanationReportGenerator, XAIVisualizer
"""

from app.explainability.explanation_config import XAIConfig
from app.explainability.explanation_result import ExplanationResult
from app.explainability.feature_metadata import FeatureMetadata
from app.explainability.explanation_registry import ExplanationRegistry, register_explainer
from app.explainability.explanation_engine import ExplanationEngine
from app.explainability.explanation_cache import ExplanationCache
from app.explainability.explanation_validator import ExplanationValidator, ValidationReport
from app.explainability.explanation_serializer import ExplanationSerializer
from app.explainability.explanation_statistics import ExplanationStatistics
from app.explainability.explanation_comparator import ExplanationComparator
from app.explainability.visualization_metadata import VisualizationMetadata
from app.explainability.explanation_logger import ExplanationLogger
from app.explainability.explanation_pipeline import ExplanationPipeline

# Legacy backward compatibility exports
from app.explainability.explainer import AegisExplainer
from app.explainability.xai_engine import AegisExplainabilityEngine
from app.explainability.shap_explainer import AegisSHAPExplainer
from app.explainability.lime_explainer import AegisLIMEExplainer
from app.explainability.saliency import GradientSaliencyAnalyzer
from app.explainability.feature_importance import FeatureImportanceAnalyzer
from app.explainability.attention_visualizer import AttentionVisualizer
from app.explainability.quantum_importance import QuantumImportanceAnalyzer
from app.explainability.explanation_report import ExplanationReportGenerator
from app.explainability.visualization import XAIVisualizer

from app.explainability.xai_utils import (
    to_numpy,
    to_tensor,
    normalize_importance_scores,
    rank_importance_scores,
    validate_feature_names,
    ensure_dir,
    normalize_feature_importance,
    rank_features,
    extract_top_k_features,
    top_k_extraction,
    threshold_importance,
    timer,
    set_seed,
    get_device,
    to_device,
)

__all__ = [
    # New Task 7.1 XAI Foundation Suite
    "XAIConfig",
    "ExplanationResult",
    "FeatureMetadata",
    "ExplanationRegistry",
    "register_explainer",
    "ExplanationEngine",
    "ExplanationCache",
    "ExplanationValidator",
    "ValidationReport",
    "ExplanationSerializer",
    "ExplanationStatistics",
    "ExplanationComparator",
    "VisualizationMetadata",
    "ExplanationLogger",
    "ExplanationPipeline",
    # Legacy Task 5.1 & Task 5.4 Components
    "AegisExplainer",
    "AegisExplainabilityEngine",
    "AegisSHAPExplainer",
    "AegisLIMEExplainer",
    "GradientSaliencyAnalyzer",
    "FeatureImportanceAnalyzer",
    "AttentionVisualizer",
    "QuantumImportanceAnalyzer",
    "ExplanationReportGenerator",
    "XAIVisualizer",
    # Utilities
    "to_numpy",
    "to_tensor",
    "normalize_importance_scores",
    "rank_importance_scores",
    "validate_feature_names",
    "ensure_dir",
    "normalize_feature_importance",
    "rank_features",
    "extract_top_k_features",
    "top_k_extraction",
    "threshold_importance",
    "timer",
    "set_seed",
    "get_device",
    "to_device",
]
