"""
Model Configuration Module for Aegis Quantum AI (Tasks 3.9 + 8.1).

Defines AegisModelConfig dataclass supporting validation, default presets, and JSON serialization.
Task 8.1 adds AEGIS_PRESETS and from_preset() for the experimental training campaign.
"""

from dataclasses import dataclass, field, asdict
import json
import os
from typing import Dict, Any, Optional


@dataclass
class AegisModelConfig:
    """
    Configuration System for Aegis Quantum AI.

    Parameters
    ----------
    input_dim : int, default=40
        Dimension of raw input dataset features.
    embedding_dim : int, default=128
        Dimension of dense Feature Embedding vectors.
    transformer_layers : int, default=2
        Number of Custom Transformer Encoder layers.
    transformer_heads : int, default=8
        Number of Transformer self-attention heads (embedding_dim must be divisible by transformer_heads).
    compression_dim : int, default=64
        Target compressed feature dimension for AFC.
    num_qubits : int, default=8
        Number of logical qubits for QFE and VQC.
    quantum_layers : int, default=2
        Number of variational quantum circuit layers in VQC.
    fusion_dim : int, default=64
        Fused feature dimension for RHF and TAR.
    attention_heads : int, default=4
        Number of threat attention heads in TAR (fusion_dim must be divisible by attention_heads).
    classifier_hidden_dim : int, default=128
        Hidden dimension of ITCH classification MLP.
    num_classes : int, default=5
        Number of target threat classification classes.
    dropout : float, default=0.1
        Global dropout probability across neural network layers.
    device_name : str, default='default.qubit'
        PennyLane quantum device identifier ('default.qubit', 'lightning.qubit', 'ibm_quantum', 'aws_braket').
    shots : Optional[int], default=None
        Number of measurement shots for VQC (None for exact analytic expectation values).
    random_seed : Optional[int], default=42
        Random seed for reproducibility.
    model_version : str, default='v1.0-Research'
        Model architecture version string.
    """

    input_dim: int = 40
    embedding_dim: int = 128
    transformer_layers: int = 2
    transformer_heads: int = 8
    compression_dim: int = 64
    num_qubits: int = 8
    quantum_layers: int = 2
    fusion_dim: int = 64
    attention_heads: int = 4
    classifier_hidden_dim: int = 128
    num_classes: int = 5
    dropout: float = 0.1
    device_name: str = "default.qubit"
    shots: Optional[int] = None
    random_seed: Optional[int] = 42
    model_version: str = "v1.0-Research"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """
        Validates configuration consistency and numerical constraints.

        Raises
        ------
        ValueError
            If dimensions are invalid, non-positive, or non-divisible by head counts.
        """
        positive_fields = [
            ("input_dim", self.input_dim),
            ("embedding_dim", self.embedding_dim),
            ("transformer_layers", self.transformer_layers),
            ("transformer_heads", self.transformer_heads),
            ("compression_dim", self.compression_dim),
            ("num_qubits", self.num_qubits),
            ("quantum_layers", self.quantum_layers),
            ("fusion_dim", self.fusion_dim),
            ("attention_heads", self.attention_heads),
            ("classifier_hidden_dim", self.classifier_hidden_dim),
            ("num_classes", self.num_classes),
        ]

        for name, val in positive_fields:
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"Configuration parameter '{name}' must be a positive integer, got {val}.")

        if not isinstance(self.dropout, (int, float)) or not (0.0 <= self.dropout <= 1.0):
            raise ValueError(f"dropout must be a float between 0.0 and 1.0, got {self.dropout}.")

        if self.embedding_dim % self.transformer_heads != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by transformer_heads ({self.transformer_heads})."
            )

        if self.fusion_dim % self.attention_heads != 0:
            raise ValueError(
                f"fusion_dim ({self.fusion_dim}) must be divisible by attention_heads ({self.attention_heads})."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Converts configuration dataclass to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AegisModelConfig":
        """Creates configuration instance from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)

    def to_json_file(self, file_path: str) -> None:
        """Saves configuration to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def from_json_file(cls, file_path: str) -> "AegisModelConfig":
        """Loads configuration from JSON file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Configuration file not found at '{file_path}'.")
        with open(file_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict(d)

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "AegisModelConfig":
        """
        Creates a pre-validated AegisModelConfig from a named size preset.

        Task 8.1 experimental campaign uses these presets for systematic scaling studies.
        All presets use 4 qubits and analytic simulation (shots=None) for tractable runtime.

        Parameters
        ----------
        preset_name : str
            One of 'small', 'base', 'large', 'research' (case-insensitive).
        **overrides : Any
            Optional field overrides applied after preset defaults.

        Returns
        -------
        AegisModelConfig
            Validated configuration instance.

        Raises
        ------
        ValueError
            If preset_name is not recognised.

        Examples
        --------
        >>> cfg = AegisModelConfig.from_preset('base', num_classes=8)
        >>> cfg = AegisModelConfig.from_preset('small', input_dim=78)
        """
        key = preset_name.strip().lower()
        if key not in AEGIS_PRESETS:
            valid = list(AEGIS_PRESETS.keys())
            raise ValueError(f"Unknown preset '{preset_name}'. Valid presets: {valid}.")
        params = dict(AEGIS_PRESETS[key])
        params.update(overrides)
        return cls(**params)

    @property
    def preset_label(self) -> str:
        """Returns the closest matching preset name for display purposes."""
        return self.model_version


# ---------------------------------------------------------------------------
# Aegis Model Size Presets — Task 8.1 Experimental Campaign
# ---------------------------------------------------------------------------
# Invariants enforced by AegisModelConfig.validate():
#   embedding_dim  % transformer_heads == 0
#   fusion_dim     % attention_heads   == 0
#
# Preset philosophy:
#   Small    — fast smoke-tests, CI, ablation; ~90K classical params
#   Base     — default research config; ~500K classical params
#   Large    — scaling study; ~3M classical params
#   Research — maximum capacity; ~14M classical params
#
# All presets use num_qubits=4 for tractable PennyLane CPU simulation.
# ---------------------------------------------------------------------------
AEGIS_PRESETS: Dict[str, Dict[str, Any]] = {
    "small": {
        "input_dim": 40,
        "embedding_dim": 64,
        "transformer_layers": 1,
        "transformer_heads": 4,       # 64 / 4 = 16  ✓
        "compression_dim": 32,
        "num_qubits": 4,
        "quantum_layers": 1,
        "fusion_dim": 32,
        "attention_heads": 4,          # 32 / 4 = 8   ✓
        "classifier_hidden_dim": 64,
        "num_classes": 5,
        "dropout": 0.1,
        "device_name": "default.qubit",
        "shots": None,
        "random_seed": 42,
        "model_version": "v1.0-Small",
    },
    "base": {
        "input_dim": 40,
        "embedding_dim": 128,
        "transformer_layers": 2,
        "transformer_heads": 8,       # 128 / 8 = 16 ✓
        "compression_dim": 64,
        "num_qubits": 4,
        "quantum_layers": 2,
        "fusion_dim": 64,
        "attention_heads": 4,          # 64 / 4 = 16  ✓
        "classifier_hidden_dim": 128,
        "num_classes": 5,
        "dropout": 0.1,
        "device_name": "default.qubit",
        "shots": None,
        "random_seed": 42,
        "model_version": "v1.0-Base",
    },
    "large": {
        "input_dim": 40,
        "embedding_dim": 256,
        "transformer_layers": 3,
        "transformer_heads": 8,       # 256 / 8 = 32 ✓
        "compression_dim": 128,
        "num_qubits": 4,
        "quantum_layers": 3,
        "fusion_dim": 128,
        "attention_heads": 8,          # 128 / 8 = 16 ✓
        "classifier_hidden_dim": 256,
        "num_classes": 5,
        "dropout": 0.1,
        "device_name": "default.qubit",
        "shots": None,
        "random_seed": 42,
        "model_version": "v1.0-Large",
    },
    "research": {
        "input_dim": 40,
        "embedding_dim": 512,
        "transformer_layers": 4,
        "transformer_heads": 8,       # 512 / 8 = 64 ✓
        "compression_dim": 256,
        "num_qubits": 4,
        "quantum_layers": 4,
        "fusion_dim": 256,
        "attention_heads": 8,          # 256 / 8 = 32 ✓
        "classifier_hidden_dim": 512,
        "num_classes": 5,
        "dropout": 0.1,
        "device_name": "default.qubit",
        "shots": None,
        "random_seed": 42,
        "model_version": "v1.0-Research",
    },
}
