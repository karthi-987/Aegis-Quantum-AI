"""
Model Preset Registry for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Centralised registry providing instantiated AegisModelConfig objects for each
named size preset, along with human-readable parameter count estimates and
runtime profiles. Used by the experimental campaign to iterate model scales.
"""

from typing import Dict, List, Optional

from app.ai.model.model_config import AegisModelConfig, AEGIS_PRESETS


# ---------------------------------------------------------------------------
# Approximate parameter counts (classical components only; quantum params
# are separately counted via model.quantum_parameter_count()).
# Values are computed analytically from preset architecture dimensions.
# ---------------------------------------------------------------------------
_PRESET_PROFILES: Dict[str, Dict] = {
    "small": {
        "approx_classical_params": 91_000,
        "approx_quantum_params": 16,          # 4 qubits × 4 layers × 1 gate param
        "expected_train_time_fast": "< 5s",   # fast-mode estimate
        "expected_train_time_full": "~2 min",
        "memory_mb": 64,
        "description": "Compact model for fast iteration and ablation studies.",
    },
    "base": {
        "approx_classical_params": 520_000,
        "approx_quantum_params": 32,
        "expected_train_time_fast": "< 15s",
        "expected_train_time_full": "~8 min",
        "memory_mb": 128,
        "description": "Balanced model — default for the experimental campaign.",
    },
    "large": {
        "approx_classical_params": 3_200_000,
        "approx_quantum_params": 48,
        "expected_train_time_fast": "< 60s",
        "expected_train_time_full": "~35 min",
        "memory_mb": 512,
        "description": "Scaling study — run with run_large_models=True.",
    },
    "research": {
        "approx_classical_params": 14_500_000,
        "approx_quantum_params": 64,
        "expected_train_time_fast": "~2 min",
        "expected_train_time_full": "~3 hr",
        "memory_mb": 1024,
        "description": "Maximum capacity — recommended for GPU execution only.",
    },
}


class ModelPresetRegistry:
    """
    Centralised Model Preset Registry for Task 8.1.

    Provides AegisModelConfig instances by name with optional field overrides,
    and exposes human-readable profiles for logging and reporting.

    Usage
    -----
    >>> registry = ModelPresetRegistry()
    >>> config = registry.get("base", num_classes=5, input_dim=40)
    >>> all_configs = registry.get_campaign_configs()
    """

    PRESET_ORDER = ["small", "base", "large", "research"]

    def __init__(self) -> None:
        self._configs: Dict[str, AegisModelConfig] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, preset_name: str, **overrides) -> AegisModelConfig:
        """
        Returns an AegisModelConfig for the named preset.

        Parameters
        ----------
        preset_name : str
            One of 'small', 'base', 'large', 'research'.
        **overrides
            Optional field overrides (e.g., ``num_classes=8``).

        Returns
        -------
        AegisModelConfig
            Fully validated configuration instance.
        """
        key = preset_name.strip().lower()
        if overrides:
            # Always create fresh instance with overrides
            return AegisModelConfig.from_preset(key, **overrides)

        if key not in self._configs:
            self._configs[key] = AegisModelConfig.from_preset(key)
        return self._configs[key]

    def get_campaign_configs(
        self,
        preset_names: Optional[List[str]] = None,
        num_classes: int = 5,
        input_dim: int = 40,
    ) -> Dict[str, AegisModelConfig]:
        """
        Returns an ordered dict of preset → AegisModelConfig for the campaign.

        Parameters
        ----------
        preset_names : Optional[List[str]]
            Subset of presets to return; defaults to all four.
        num_classes : int
            Number of target classes (campaign-wide setting).
        input_dim : int
            Input feature dimension (campaign-wide setting).

        Returns
        -------
        Dict[str, AegisModelConfig]
            Ordered mapping from preset name to configuration.
        """
        names = preset_names or self.PRESET_ORDER
        return {
            name: self.get(name, num_classes=num_classes, input_dim=input_dim)
            for name in names
            if name in AEGIS_PRESETS
        }

    def profile(self, preset_name: str) -> Dict:
        """Returns the human-readable runtime profile for a preset."""
        key = preset_name.strip().lower()
        return dict(_PRESET_PROFILES.get(key, {}))

    def print_registry_summary(self, preset_names: Optional[List[str]] = None) -> None:
        """Prints a formatted summary of all presets to stdout."""
        names = preset_names or self.PRESET_ORDER
        line = "=" * 90
        print(f"\n{line}")
        print("  AEGIS MODEL PRESET REGISTRY — Task 8.1 Experimental Campaign")
        print(line)
        header = f"{'Preset':<12} | {'Classical Params':>18} | {'Quant. Params':>14} | {'Memory':>8} | {'Train (full)':<14}"
        print(header)
        print("-" * 90)
        for name in names:
            if name not in AEGIS_PRESETS:
                continue
            p = _PRESET_PROFILES.get(name, {})
            print(
                f"{name.capitalize():<12} | "
                f"{p.get('approx_classical_params', 0):>18,} | "
                f"{p.get('approx_quantum_params', 0):>14} | "
                f"{p.get('memory_mb', '?'):>6} MB | "
                f"{p.get('expected_train_time_full', '?'):<14}"
            )
        print(line + "\n")

    @property
    def preset_names(self) -> List[str]:
        """Returns list of all registered preset names."""
        return list(AEGIS_PRESETS.keys())
