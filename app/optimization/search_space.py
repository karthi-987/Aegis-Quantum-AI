"""
Search Space Definition Module for Aegis Quantum AI (Tasks 5.3 + 6.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Hyperparameter Search Space Definition:
Defines continuous, discrete, categorical, and conditional search spaces across model architecture
and training hyperparameters:
- learning_rate, batch_size, optimizer, scheduler, dropout
- embedding_dimension, transformer_layers, attention_heads (transformer_heads)
- compression_dimension, number_of_qubits (num_qubits), VQC layers (quantum_layers)
- fusion_dimension, classifier_hidden_dimension, loss_function
- label_smoothing, focal_gamma, weight_decay, warmup_steps
- early_stopping_patience, gradient_clip
"""

import itertools
import random
from typing import Dict, Any, List, Optional, Union, Callable
import numpy as np

from app.optimization.optimization_utils import validate_search_space, sample_parameter_value


class ParameterDomain:
    """
    Defines individual hyperparameter domain (continuous, discrete, categorical, conditional).
    """

    def __init__(
        self,
        name: str,
        param_type: str,
        bounds_or_choices: Any,
        log_scale: bool = False,
        condition: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> None:
        self.name = name
        self.param_type = param_type.lower()  # 'continuous', 'discrete', 'categorical'
        self.bounds_or_choices = bounds_or_choices
        self.log_scale = log_scale
        self.condition = condition

    def is_active(self, config: Dict[str, Any]) -> bool:
        """Checks if conditional hyperparameter is active for given configuration state."""
        if self.condition is None:
            return True
        return self.condition(config)

    def sample(self) -> Any:
        return sample_parameter_value(self.name, self.bounds_or_choices)


class SearchSpace:
    """
    Task 6.4 SearchSpace implementation supporting comprehensive parameter types and conditions.
    """

    DEFAULT_CONFIG_BOUNDS: Dict[str, Any] = {
        "learning_rate": (1e-4, 1e-2),
        "batch_size": [16, 32, 64],
        "optimizer": ["adamw", "adam", "sgd"],
        "scheduler": ["cosine", "step", "reduce_on_plateau"],
        "dropout": (0.0, 0.5),
        "embedding_dimension": [32, 64, 128],
        "transformer_layers": [1, 2, 4],
        "attention_heads": [2, 4, 8],
        "compression_dimension": [8, 16, 32],
        "number_of_qubits": [4, 8],
        "quantum_layers": [2, 4, 6],
        "fusion_dimension": [32, 64, 128],
        "classifier_hidden_dimension": [64, 128, 256],
        "loss_function": ["cross_entropy", "focal_loss", "label_smoothing"],
        "label_smoothing": (0.0, 0.2),
        "focal_gamma": (1.0, 5.0),
        "weight_decay": (1e-5, 1e-3),
        "warmup_steps": [0, 100, 500],
        "early_stopping_patience": [3, 5, 10],
        "gradient_clip": (0.5, 5.0),
    }

    def __init__(self, custom_space: Optional[Dict[str, Any]] = None) -> None:
        self.space = custom_space or dict(self.DEFAULT_CONFIG_BOUNDS)
        self.domains: Dict[str, ParameterDomain] = {}
        self.conditions: Dict[str, Callable[[Dict[str, Any]], bool]] = {}

        self._parse_space()

    def _parse_space(self) -> None:
        """Parses space dictionary into ParameterDomain objects."""
        for name, domain in self.space.items():
            if isinstance(domain, list):
                if all(isinstance(x, (int, float)) for x in domain):
                    ptype = "discrete"
                else:
                    ptype = "categorical"
                self.domains[name] = ParameterDomain(name, ptype, domain)
            elif isinstance(domain, tuple):
                self.domains[name] = ParameterDomain(name, "continuous", domain)
            else:
                self.domains[name] = ParameterDomain(name, "categorical", [domain])

    def add_condition(self, param_name: str, condition_fn: Callable[[Dict[str, Any]], bool]) -> None:
        """Adds a conditional activation rule for a hyperparameter."""
        self.conditions[param_name] = condition_fn
        if param_name in self.domains:
            self.domains[param_name].condition = condition_fn

    def sample_configuration(self) -> Dict[str, Any]:
        return self.sample_random_config()

    def sample_random_config(self) -> Dict[str, Any]:
        """Samples a single valid hyperparameter configuration."""
        config: Dict[str, Any] = {}

        for name, domain in self.space.items():
            # Check conditional rule
            if name in self.conditions and not self.conditions[name](config):
                continue
            config[name] = sample_parameter_value(name, domain)

        # Standardize aliases for Aegis Quantum AI compatibility
        if "embedding_dimension" in config and "embedding_dim" not in config:
            config["embedding_dim"] = config["embedding_dimension"]
        if "attention_heads" in config and "transformer_heads" not in config:
            config["transformer_heads"] = config["attention_heads"]
        if "compression_dimension" in config and "compression_dim" not in config:
            config["compression_dim"] = config["compression_dimension"]
        if "number_of_qubits" in config and "num_qubits" not in config:
            config["num_qubits"] = config["number_of_qubits"]
        if "classifier_hidden_dimension" in config and "classifier_hidden_dim" not in config:
            config["classifier_hidden_dim"] = config["classifier_hidden_dimension"]

        return config

    def validate_config(self, config: Dict[str, Any]) -> bool:
        """Validates whether a configuration conforms to search space boundaries."""
        for key, val in config.items():
            if key in self.space:
                domain = self.space[key]
                if isinstance(domain, list) and val not in domain:
                    return False
                elif isinstance(domain, tuple) and len(domain) == 2:
                    if not (domain[0] <= val <= domain[1]):
                        return False
        return True

    def generate_grid_configs(self, max_grid_size: int = 100) -> List[Dict[str, Any]]:
        """Generates grid configurations across discrete choices up to max_grid_size."""
        grid_domains: Dict[str, List[Any]] = {}

        for key, domain in self.space.items():
            if isinstance(domain, list):
                grid_domains[key] = domain
            elif isinstance(domain, tuple) and len(domain) == 2:
                grid_domains[key] = [
                    domain[0],
                    (domain[0] + domain[1]) / 2.0,
                    domain[1],
                ]
            else:
                grid_domains[key] = [domain]

        keys = list(grid_domains.keys())
        configs = []
        seen = set()

        for _ in range(max_grid_size * 5):
            if len(configs) >= max_grid_size:
                break
            cfg = {k: random.choice(grid_domains[k]) for k in keys}
            cfg_tuple = tuple(cfg[k] for k in keys)
            if cfg_tuple not in seen:
                seen.add(cfg_tuple)
                if "embedding_dimension" in cfg:
                    cfg["embedding_dim"] = cfg["embedding_dimension"]
                if "attention_heads" in cfg:
                    cfg["transformer_heads"] = cfg["attention_heads"]
                if "number_of_qubits" in cfg:
                    cfg["num_qubits"] = cfg["number_of_qubits"]
                configs.append(cfg)

        return configs


class AegisSearchSpace(SearchSpace):
    """
    Task 5.3 AegisSearchSpace wrapper class for 100% backward compatibility.
    """

    DEFAULT_SPACE: Dict[str, Any] = {
        "learning_rate": (1e-4, 1e-2),
        "batch_size": [16, 32, 64],
        "weight_decay": (1e-5, 1e-3),
        "dropout": (0.0, 0.5),
        "embedding_dim": [32, 64, 128],
        "transformer_heads": [2, 4, 8],
        "transformer_layers": [1, 2, 4],
        "compression_dim": [8, 16, 32],
        "num_qubits": [4, 8],
        "quantum_layers": [2, 4, 6],
        "fusion_dim": [32, 64, 128],
        "classifier_hidden_dim": [64, 128, 256],
        "optimizer": ["adamw", "adam", "sgd"],
        "scheduler": ["cosine", "step", "reduce_on_plateau"],
        "loss_function": ["cross_entropy", "focal_loss", "label_smoothing"],
        "gradient_clip": (0.5, 5.0),
    }

    def __init__(self, custom_space: Optional[Dict[str, Any]] = None) -> None:
        space = custom_space or dict(self.DEFAULT_SPACE)
        validate_search_space(space)
        super().__init__(custom_space=space)
