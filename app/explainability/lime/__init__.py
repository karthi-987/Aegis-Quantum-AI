"""
LIME Integration Package for Aegis Quantum AI (Task 7.3).

Provides LIMEConfig, LIMEExplainer, LIMEEngine, NeighborhoodGenerator, InterpretableSurrogateModel,
LIMEModelWrapper, LIMEVisualizer, LIMEStatistics, LIMEReportGenerator, LIMECache, and LIMEUtils.

Automatically registers LIMEExplainer with ExplanationRegistry on import.
"""

from app.explainability.lime.lime_config import LIMEConfig
from app.explainability.lime.neighborhood_generator import NeighborhoodGenerator
from app.explainability.lime.surrogate_model import InterpretableSurrogateModel
from app.explainability.lime.lime_wrapper import LIMEModelWrapper
from app.explainability.lime.lime_engine import LIMEEngine
from app.explainability.lime.lime_explainer import LIMEExplainer
from app.explainability.lime.lime_visualizer import LIMEVisualizer
from app.explainability.lime.lime_statistics import LIMEStatistics
from app.explainability.lime.lime_report import LIMEReportGenerator
from app.explainability.lime.lime_cache import LIMECache
from app.explainability.lime.lime_utils import LIMEUtils

from app.explainability.explanation_registry import ExplanationRegistry

# Automatic Registration of LIMEExplainer in ExplanationRegistry
try:
    ExplanationRegistry.register(
        name="lime",
        target=LIMEExplainer,
        priority=90,
        aliases=["lime_tabular", "surrogate", "local_surrogate"],
        version="1.0.0",
        overwrite=True,
    )
except Exception as e:
    pass

__all__ = [
    "LIMEConfig",
    "LIMEExplainer",
    "LIMEEngine",
    "NeighborhoodGenerator",
    "InterpretableSurrogateModel",
    "LIMEModelWrapper",
    "LIMEVisualizer",
    "LIMEStatistics",
    "LIMEReportGenerator",
    "LIMECache",
    "LIMEUtils",
]
