"""
SHAP Configuration Module for Aegis Quantum AI (Task 7.2).

Defines SHAPConfig dataclass for controlling SHAP explainer types, background sampling
strategies, sample sizes, normalization, interaction values, random seeds, and export formats.
"""

from dataclasses import dataclass, field, asdict
import json
import os
from typing import Dict, Any, List, Optional, Union


@dataclass
class SHAPConfig:
    """
    Configuration container for SHAP explanation algorithms.
    """

    explainer_type: str = "auto"  # Options: 'auto', 'kernel', 'tree', 'deep', 'exact', 'sampling', 'partition'
    background_size: int = 100
    sampling_strategy: str = "kmeans"  # Options: 'kmeans', 'random', 'stratified', 'user', 'cached'
    batch_size: int = 50
    top_k_features: int = 10
    normalize_values: bool = True
    absolute_values: bool = False
    interaction_values: bool = False
    random_seed: int = 42
    device: str = "cpu"
    cache_enabled: bool = True
    visualization_enabled: bool = True
    export_formats: List[str] = field(default_factory=lambda: ["json", "csv", "markdown", "html"])
    output_dir: str = "results/shap"
    nsamples: int = 100
    l1_reg: str = "auto"

    def validate(self) -> bool:
        """
        Validates parameter values and types.

        Returns
        -------
        bool
            True if valid, raises ValueError otherwise.
        """
        valid_explainers = {"auto", "kernel", "tree", "deep", "exact", "sampling", "partition"}
        if self.explainer_type not in valid_explainers:
            raise ValueError(f"Invalid explainer_type '{self.explainer_type}'. Expected one of {valid_explainers}")

        valid_strategies = {"kmeans", "random", "stratified", "user", "cached"}
        if self.sampling_strategy not in valid_strategies:
            raise ValueError(f"Invalid sampling_strategy '{self.sampling_strategy}'. Expected one of {valid_strategies}")

        if self.background_size <= 0:
            raise ValueError(f"background_size must be positive, got {self.background_size}")
        if self.top_k_features <= 0:
            raise ValueError(f"top_k_features must be positive, got {self.top_k_features}")
        if self.nsamples <= 0:
            raise ValueError(f"nsamples must be positive, got {self.nsamples}")

        return True

    def to_dict(self) -> Dict[str, Any]:
        """Converts configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SHAPConfig":
        """Constructs SHAPConfig from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        config = cls(**filtered)
        config.validate()
        return config

    def to_json(self, indent: int = 2) -> str:
        """Serializes configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "SHAPConfig":
        """Deserializes SHAPConfig from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def copy(self, **kwargs) -> "SHAPConfig":
        """Returns a copy of configuration with optional updated parameters."""
        d = self.to_dict()
        d.update(kwargs)
        return SHAPConfig.from_dict(d)
