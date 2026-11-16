"""
SHAP Integration Package for Aegis Quantum AI (Task 7.2).

Provides SHAPConfig, SHAPExplainer, SHAPEngine, SHAPBackgroundSelector, SHAPModelWrapper,
SHAPVisualizer, SHAPStatistics, SHAPReportGenerator, SHAPCache, and SHAPUtils.

Automatically registers SHAPExplainer with ExplanationRegistry on import.
"""

from app.explainability.shap.shap_config import SHAPConfig
from app.explainability.shap.shap_background import SHAPBackgroundSelector
from app.explainability.shap.shap_wrapper import SHAPModelWrapper
from app.explainability.shap.shap_engine import SHAPEngine
from app.explainability.shap.shap_explainer import SHAPExplainer
from app.explainability.shap.shap_visualizer import SHAPVisualizer
from app.explainability.shap.shap_statistics import SHAPStatistics
from app.explainability.shap.shap_report import SHAPReportGenerator
from app.explainability.shap.shap_cache import SHAPCache
from app.explainability.shap.shap_utils import SHAPUtils

from app.explainability.explanation_registry import ExplanationRegistry

# Automatic Registration of SHAPExplainer in ExplanationRegistry
try:
    ExplanationRegistry.register(
        name="shap",
        target=SHAPExplainer,
        priority=100,
        aliases=["shapley", "kernel_shap", "tree_shap"],
        version="1.0.0",
        overwrite=True,
    )
except Exception as e:
    pass

__all__ = [
    "SHAPConfig",
    "SHAPExplainer",
    "SHAPEngine",
    "SHAPBackgroundSelector",
    "SHAPModelWrapper",
    "SHAPVisualizer",
    "SHAPStatistics",
    "SHAPReportGenerator",
    "SHAPCache",
    "SHAPUtils",
]
