"""
Configuration Manager Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Unified Hierarchical Configuration:
Research experiments typically span multiple independently-versioned config
namespaces (model architecture, training hyperparameters, dataset, experiment
tracking, benchmarking).  This manager:

  1. Merges all namespaces into a single ``PipelineConfig`` object.
  2. Supports loading from JSON, YAML (if PyYAML installed), or plain dict.
  3. Applies hierarchical override: defaults → base file → runtime overrides.
  4. Exports the merged config as JSON for full reproducibility tracing.
"""

import json
import os
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Union

from app.ai.model.model_config import AegisModelConfig
from app.training.config.training_config import TrainingConfig
from app.core.logging import logger


# ---------------------------------------------------------------------------
# PipelineConfig dataclass
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """
    Unified pipeline configuration merging all Aegis sub-configs.

    Attributes
    ----------
    pipeline_name : str
        Human-readable pipeline identifier.
    output_dir : str
        Root directory for all pipeline artifacts.
    stages : List[str]
        Ordered list of stages to execute.
    model_config : Optional[Dict[str, Any]]
        AegisModelConfig kwargs override dict.
    training_config : Optional[Dict[str, Any]]
        TrainingConfig kwargs override dict.
    dataset_config : Optional[Dict[str, Any]]
        Dataset-related settings (path, splits, column names).
    experiment_config : Optional[Dict[str, Any]]
        Experiment tracking settings.
    benchmark_config : Optional[Dict[str, Any]]
        Benchmarking settings.
    explainability_config : Optional[Dict[str, Any]]
        XAI settings.
    dashboard_config : Optional[Dict[str, Any]]
        Dashboard export settings.
    deployment_config : Optional[Dict[str, Any]]
        Deployment preparation settings.
    extra : Dict[str, Any]
        Any additional config parameters.
    """

    pipeline_name: str = "aegis_research_pipeline"
    output_dir: str = "results/pipeline"
    stages: List[str] = field(default_factory=lambda: [
        "dataset", "training", "evaluation",
        "explainability", "benchmark", "report",
    ])

    # Sub-configs
    model_config: Optional[Dict[str, Any]] = None
    training_config: Optional[Dict[str, Any]] = None
    dataset_config: Optional[Dict[str, Any]] = None
    experiment_config: Optional[Dict[str, Any]] = None
    benchmark_config: Optional[Dict[str, Any]] = None
    explainability_config: Optional[Dict[str, Any]] = None
    dashboard_config: Optional[Dict[str, Any]] = None
    deployment_config: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts to JSON-serialisable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PipelineConfig":
        """Creates from dictionary; ignores unknown keys."""
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def build_model_config(self) -> AegisModelConfig:
        """
        Instantiate ``AegisModelConfig`` from ``self.model_config`` overrides.

        Returns
        -------
        AegisModelConfig
        """
        overrides = self.model_config or {}
        return AegisModelConfig(**overrides)

    def build_training_config(self) -> TrainingConfig:
        """
        Instantiate ``TrainingConfig`` from ``self.training_config`` overrides.

        Returns
        -------
        TrainingConfig
        """
        overrides = self.training_config or {}
        return TrainingConfig(**overrides)


# ---------------------------------------------------------------------------
# ConfigurationManager
# ---------------------------------------------------------------------------

class ConfigurationManager:
    """
    Hierarchical Configuration Manager for Aegis Quantum AI Pipelines.

    Loads, merges, validates, and exports ``PipelineConfig`` objects from
    JSON, YAML, or raw Python dict sources.

    Parameters
    ----------
    base_config : Optional[PipelineConfig], default=None
        Default base configuration.  If ``None`` a default ``PipelineConfig``
        is used.

    Examples
    --------
    >>> mgr = ConfigurationManager()
    >>> mgr.load_dict({"pipeline_name": "my_exp", "output_dir": "results"})
    >>> cfg = mgr.get_config()
    """

    def __init__(self, base_config: Optional[PipelineConfig] = None) -> None:
        self._config: PipelineConfig = base_config or PipelineConfig()

    # ── Loaders ──────────────────────────────────────────────────────────────

    def load_dict(self, d: Dict[str, Any]) -> "ConfigurationManager":
        """
        Merge a configuration dictionary into the current config.

        Unknown keys are stored in ``extra``.

        Parameters
        ----------
        d : Dict[str, Any]

        Returns
        -------
        ConfigurationManager
            Self, for chaining.
        """
        known_fields = set(PipelineConfig.__dataclass_fields__)
        known = {k: v for k, v in d.items() if k in known_fields}
        unknown = {k: v for k, v in d.items() if k not in known_fields}

        # Build merged extra
        merged_extra = dict(self._config.extra)
        merged_extra.update(unknown)

        base = asdict(self._config)
        base.update(known)
        base["extra"] = merged_extra

        self._config = PipelineConfig.from_dict(base)
        logger.debug(f"[ConfigurationManager] Merged dict overrides: {list(known.keys())}")
        return self

    def load_json(self, path: str) -> "ConfigurationManager":
        """
        Load configuration from a JSON file.

        Parameters
        ----------
        path : str
            Path to JSON config file.

        Returns
        -------
        ConfigurationManager
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: '{path}'")
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        logger.info(f"[ConfigurationManager] Loaded JSON config from '{path}'")
        return self.load_dict(d)

    def load_yaml(self, path: str) -> "ConfigurationManager":
        """
        Load configuration from a YAML file (requires PyYAML).

        Parameters
        ----------
        path : str

        Returns
        -------
        ConfigurationManager
        """
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PyYAML is not installed. Install via: pip install pyyaml"
            ) from exc

        if not os.path.exists(path):
            raise FileNotFoundError(f"YAML config file not found: '{path}'")
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        logger.info(f"[ConfigurationManager] Loaded YAML config from '{path}'")
        return self.load_dict(d or {})

    def apply_overrides(self, **kwargs: Any) -> "ConfigurationManager":
        """
        Apply arbitrary keyword overrides.

        Parameters
        ----------
        **kwargs
            Field name → value pairs to override.

        Returns
        -------
        ConfigurationManager
        """
        return self.load_dict(kwargs)

    # ── Getters ───────────────────────────────────────────────────────────────

    def get_config(self) -> PipelineConfig:
        """Return the current merged ``PipelineConfig``."""
        return self._config

    def get_training_config(self) -> TrainingConfig:
        """Build and return a ``TrainingConfig`` from training overrides."""
        return self._config.build_training_config()

    def get_model_config(self) -> AegisModelConfig:
        """Build and return an ``AegisModelConfig`` from model overrides."""
        return self._config.build_model_config()

    # ── Export ────────────────────────────────────────────────────────────────

    def export_json(self, path: str) -> str:
        """
        Export the current config to a JSON file.

        Parameters
        ----------
        path : str

        Returns
        -------
        str
            Absolute path of the written file.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._config.to_dict(), f, indent=2, default=str)
        logger.info(f"[ConfigurationManager] Exported config → '{path}'")
        return os.path.abspath(path)

    def summary(self) -> str:
        """Return a formatted summary string of the current config."""
        cfg = self._config
        lines = [
            "=" * 52,
            "  AEGIS PIPELINE CONFIGURATION",
            "=" * 52,
            f"  Name       : {cfg.pipeline_name}",
            f"  Output dir : {cfg.output_dir}",
            f"  Stages     : {', '.join(cfg.stages)}",
            "=" * 52,
        ]
        return "\n".join(lines)
