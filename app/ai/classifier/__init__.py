"""
Classifier Package for Aegis Quantum AI (Task 3.8).

Provides Intelligent Threat Classification Head (ITCH), ConfidenceEstimator, and PredictionMetadataBuilder modules.
"""

from app.ai.classifier.confidence_estimator import ConfidenceEstimator
from app.ai.classifier.classification_utils import PredictionMetadataBuilder
from app.ai.classifier.intelligent_classifier import IntelligentThreatClassifier

__all__ = [
    "ConfidenceEstimator",
    "PredictionMetadataBuilder",
    "IntelligentThreatClassifier",
]
