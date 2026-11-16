"""
Model Package for Aegis Quantum AI (Task 3.9).

Provides master AegisQuantumAI model, AegisModelConfig, AegisModelFactory, and CheckpointManager.
"""

from app.ai.model.model_config import AegisModelConfig
from app.ai.model.model_factory import AegisModelFactory
from app.ai.model.checkpoint import CheckpointManager
from app.ai.model.pipeline import AegisPipeline, format_model_summary
from app.ai.model.aegis_quantum_ai import AegisQuantumAI

__all__ = [
    "AegisModelConfig",
    "AegisModelFactory",
    "CheckpointManager",
    "AegisPipeline",
    "format_model_summary",
    "AegisQuantumAI",
]
