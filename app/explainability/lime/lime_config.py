"""
LIME Configuration Module for Aegis Quantum AI (Task 7.3).

Defines LIMEConfig dataclass for parameter management, validation, and serialization.
"""

from dataclasses import dataclass, field, asdict
import json
from typing import Dict, Any, List, Optional


@dataclass
class LIMEConfig:
    """
    Configuration Dataclass for LIME Explainer.
    """

    neighborhood_size: int = 500
    sampling_strategy: str = "gaussian"  # gaussian, uniform, stratified
    kernel_width: Optional[float] = None
    feature_selection_strategy: str = "auto"  # auto, ridge, lasso, top_k
    discretize_continuous: bool = False
    random_seed: int = 42
    batch_size: int = 50
    top_k_features: int = 10
    visualization_enabled: bool = True
    cache_enabled: bool = True
    output_dir: str = "results/lime"
    export_formats: List[str] = field(
        default_factory=lambda: ["json", "csv", "markdown", "html", "latex"]
    )

    VALID_SAMPLING_STRATEGIES = {"gaussian", "uniform", "stratified"}
    VALID_SELECTION_STRATEGIES = {"auto", "ridge", "lasso", "top_k", "none"}

    def validate(self) -> bool:
        """Validates configuration parameter bounds and values."""
        if self.neighborhood_size <= 0:
            raise ValueError(f"neighborhood_size must be positive, got {self.neighborhood_size}")
        if self.sampling_strategy not in self.VALID_SAMPLING_STRATEGIES:
            raise ValueError(
                f"Invalid sampling_strategy '{self.sampling_strategy}'. "
                f"Allowed: {self.VALID_SAMPLING_STRATEGIES}"
            )
        if self.feature_selection_strategy not in self.VALID_SELECTION_STRATEGIES:
            raise ValueError(
                f"Invalid feature_selection_strategy '{self.feature_selection_strategy}'. "
                f"Allowed: {self.VALID_SELECTION_STRATEGIES}"
            )
        if self.top_k_features <= 0:
            raise ValueError(f"top_k_features must be positive, got {self.top_k_features}")
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Serializes dataclass to dictionary."""
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LIMEConfig":
        """Constructs LIMEConfig instance from dictionary."""
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        config = cls(**filtered)
        config.validate()
        return config

    def to_json(self, indent: int = 2) -> str:
        """Serializes configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "LIMEConfig":
        """Constructs LIMEConfig instance from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def copy(self, **kwargs) -> "LIMEConfig":
        """Creates copy of configuration with optional updated parameters."""
        d = self.to_dict()
        d.update(kwargs)
        return self.from_dict(d)
