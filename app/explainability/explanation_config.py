"""
Explanation Configuration Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines XAIConfig for controlling explainability algorithms, caching, output paths,
visualization modes, validation strictness, export formats, and execution parameters.
"""

from dataclasses import dataclass, field, asdict
import json
import os
from typing import Dict, Any, List, Optional, Union


@dataclass
class XAIConfig:
    """
    Configuration container for Explainable AI (XAI) operations.

    Controls explanation algorithm parameters, caching strategy, visualization,
    export formatting, device selection, and validation strictness.
    """

    method: str = "default"
    cache_enabled: bool = True
    visualization_enabled: bool = True
    top_k_features: int = 10
    max_features: Optional[int] = None
    normalize_importance: bool = True
    absolute_importance: bool = False
    output_dir: str = "results/xai"
    random_seed: int = 42
    export_formats: List[str] = field(default_factory=lambda: ["json", "csv"])
    device: str = "cpu"
    precision: str = "float32"
    verbose: bool = False
    validation_mode: str = "strict"  # Options: 'strict', 'permissive', 'off'
    serialization_mode: str = "json"  # Options: 'json', 'yaml', 'csv'

    def validate(self) -> bool:
        """
        Validates configuration field values and types.

        Returns
        -------
        bool
            True if valid, raises ValueError otherwise.
        """
        if self.top_k_features <= 0:
            raise ValueError(f"top_k_features must be positive, got {self.top_k_features}")
        if self.max_features is not None and self.max_features <= 0:
            raise ValueError(f"max_features must be positive if specified, got {self.max_features}")
        if self.validation_mode not in ("strict", "permissive", "off"):
            raise ValueError(f"Invalid validation_mode: '{self.validation_mode}'")
        if self.serialization_mode not in ("json", "yaml", "csv", "html", "markdown"):
            raise ValueError(f"Invalid serialization_mode: '{self.serialization_mode}'")
        if self.precision not in ("float32", "float64", "float16"):
            raise ValueError(f"Invalid precision: '{self.precision}'")
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Converts configuration to dictionary representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "XAIConfig":
        """
        Creates an XAIConfig instance from a dictionary.

        Parameters
        ----------
        data : Dict[str, Any]

        Returns
        -------
        XAIConfig
        """
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        config = cls(**filtered)
        config.validate()
        return config

    def to_json(self, indent: int = 2) -> str:
        """Serializes configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "XAIConfig":
        """Deserializes XAIConfig from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def copy(self, **kwargs) -> "XAIConfig":
        """Returns a copy of configuration with optional updated parameters."""
        d = self.to_dict()
        d.update(kwargs)
        return XAIConfig.from_dict(d)
