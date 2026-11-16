"""
Unified Experiment Configuration Module for Aegis Quantum AI (Task 4.1).

Combines TrainingConfig and AegisModelConfig into a single experiment manifest.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional

from app.ai.model.model_config import AegisModelConfig
from app.training.config.training_config import TrainingConfig


@dataclass
class ExperimentConfig:
    """
    Unified Experiment Configuration Manifest.

    Wraps both TrainingConfig and AegisModelConfig into a single reproducible experiment object.

    Parameters
    ----------
    training_config : TrainingConfig
    model_config : AegisModelConfig
    """

    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    model_config: AegisModelConfig = field(default_factory=AegisModelConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Converts unified config to nested dictionary."""
        return {
            "training_config": self.training_config.to_dict(),
            "model_config": self.model_config.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        """Creates unified config from dictionary."""
        t_dict = d.get("training_config", {})
        m_dict = d.get("model_config", {})

        return cls(
            training_config=TrainingConfig.from_dict(t_dict),
            model_config=AegisModelConfig.from_dict(m_dict),
        )
