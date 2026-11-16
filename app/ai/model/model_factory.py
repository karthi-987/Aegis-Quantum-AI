"""
Model Factory Module for Aegis Quantum AI (Task 3.9).

Provides factory design pattern for instantiating preset architectures ('small', 'base', 'large', 'research').
"""

from typing import Dict, Any, List, Optional
from app.ai.model.model_config import AegisModelConfig


class AegisModelFactory:
    """
    Model Factory for Aegis Quantum AI.

    Presets:
    - 'small'   : Lightweight 4-qubit architecture for fast prototyping.
    - 'base'    : Standard 8-qubit architecture (default production baseline).
    - 'large'   : High-capacity 12-qubit architecture for complex threat intelligence datasets.
    - 'research': Deep 8-qubit architecture with 4 quantum layers for experimental research.
    """

    PRESETS: Dict[str, Dict[str, Any]] = {
        "small": {
            "embedding_dim": 64,
            "transformer_layers": 1,
            "transformer_heads": 4,
            "compression_dim": 32,
            "num_qubits": 4,
            "quantum_layers": 1,
            "fusion_dim": 32,
            "attention_heads": 2,
            "classifier_hidden_dim": 64,
        },
        "base": {
            "embedding_dim": 128,
            "transformer_layers": 2,
            "transformer_heads": 8,
            "compression_dim": 64,
            "num_qubits": 8,
            "quantum_layers": 2,
            "fusion_dim": 64,
            "attention_heads": 4,
            "classifier_hidden_dim": 128,
        },
        "large": {
            "embedding_dim": 256,
            "transformer_layers": 4,
            "transformer_heads": 8,
            "compression_dim": 128,
            "num_qubits": 4,
            "quantum_layers": 3,
            "fusion_dim": 128,
            "attention_heads": 8,
            "classifier_hidden_dim": 256,
        },
        "research": {
            "embedding_dim": 128,
            "transformer_layers": 3,
            "transformer_heads": 8,
            "compression_dim": 64,
            "num_qubits": 4,
            "quantum_layers": 4,
            "fusion_dim": 64,
            "attention_heads": 4,
            "classifier_hidden_dim": 128,
        },
    }

    @classmethod
    def list_presets(cls) -> List[str]:
        """Returns list of available preset model architectures."""
        return sorted(list(cls.PRESETS.keys()))

    @classmethod
    def create_config(cls, preset: str = "base", **kwargs) -> AegisModelConfig:
        """
        Creates AegisModelConfig from preset with optional parameter overrides.

        Parameters
        ----------
        preset : str, default='base'
            Preset architecture identifier ('small', 'base', 'large', 'research').
        kwargs
            Additional config overrides.

        Returns
        -------
        AegisModelConfig
            Validated configuration object.

        Raises
        ------
        ValueError
            If preset is unknown.
        """
        preset_clean = preset.strip().lower()
        if preset_clean not in cls.PRESETS:
            raise ValueError(
                f"Unknown preset '{preset}'. Available options: {cls.list_presets()}."
            )

        config_dict = cls.PRESETS[preset_clean].copy()
        config_dict.update(kwargs)

        return AegisModelConfig.from_dict(config_dict)

    @classmethod
    def create_model(cls, preset: str = "base", **kwargs):
        """
        Instantiates AegisQuantumAI model using target preset architecture.

        Parameters
        ----------
        preset : str, default='base'
            Preset architecture identifier.
        kwargs
            Config parameter overrides.

        Returns
        -------
        AegisQuantumAI
            Instantiated PyTorch model.
        """
        from app.ai.model.aegis_quantum_ai import AegisQuantumAI

        config = cls.create_config(preset=preset, **kwargs)
        return AegisQuantumAI(config=config)
