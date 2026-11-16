"""
Campaign Configuration Module for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Defines the complete configuration surface for the Task 8.1 Full Experimental Training
Campaign. Supports serialisation to JSON for experiment provenance.

Design choices:
- fast_mode enables < 60-second CI execution (1 fold, 1 seed, 2 epochs, 500 samples)
- All presets use num_qubits=4 for tractable PennyLane CPU simulation
- Datasets are mapped to unified 5-class threat taxonomy for cross-dataset comparability
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class CampaignConfig:
    """
    Top-level configuration for the Task 8.1 Experimental Training Campaign.

    Parameters
    ----------
    datasets : List[str]
        Cybersecurity benchmark datasets to evaluate.
    model_presets : List[str]
        Aegis model size presets to run ('small', 'base', 'large', 'research').
    seeds : List[int]
        Random seeds for reproducibility across 5 independent runs.
    n_folds : int
        Number of stratified K-Fold cross-validation splits.
    max_epochs : int
        Maximum training epochs per fold.
    batch_size : int
        Mini-batch size for DataLoader.
    learning_rate : float
        Adam optimizer initial learning rate.
    weight_decay : float
        L2 regularisation coefficient.
    early_stopping_patience : int
        Epochs without validation improvement before early stopping.
    grad_clip : float
        Gradient clipping norm threshold.
    num_classes : int
        Unified threat taxonomy classes across all datasets.
    input_dim : int
        Normalised feature dimension (all datasets padded/truncated to this).
    ablation_dataset : str
        Dataset on which ablation study is performed.
    run_ablation : bool
        Whether to execute ablation study.
    run_baselines : bool
        Whether to execute sklearn baseline comparisons.
    run_statistical_analysis : bool
        Whether to run paired t-tests and Wilcoxon tests.
    run_large_models : bool
        Include 'large' and 'research' presets (slower; opt-in).
    output_dir : str
        Root directory for all campaign output artefacts.
    device : str
        PyTorch compute device ('cpu' or 'cuda').
    fast_mode : bool
        When True, overrides with minimal settings for fast CI execution.
    fast_mode_epochs : int
        Epoch count override in fast mode.
    fast_mode_n_samples : int
        Dataset sample-count cap in fast mode.
    fast_mode_n_folds : int
        Number of folds in fast mode.
    fast_mode_seeds : List[int]
        Seeds list override in fast mode.
    campaign_name : str
        Human-readable experiment campaign identifier.
    """

    # --- Dataset & Model Settings ---
    datasets: List[str] = field(default_factory=lambda: [
        "NSL-KDD",
        "CICIDS2017",
        "UNSW-NB15",
        "CICIoT2023",
        "TON-IoT",
    ])
    model_presets: List[str] = field(default_factory=lambda: [
        "small", "base",
    ])
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 2024])

    # --- Cross-Validation Settings ---
    n_folds: int = 5
    max_epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    grad_clip: float = 1.0

    # --- Architecture Settings ---
    num_classes: int = 5
    input_dim: int = 40

    # --- Sub-Campaign Settings ---
    ablation_dataset: str = "CICIDS2017"
    run_ablation: bool = True
    run_baselines: bool = True
    run_statistical_analysis: bool = True
    run_large_models: bool = False

    # --- Output ---
    output_dir: str = "results/campaign_8_1"
    device: str = "cpu"

    # --- Fast Mode (CI / smoke-test) ---
    fast_mode: bool = False
    fast_mode_epochs: int = 2
    fast_mode_n_samples: int = 500
    fast_mode_n_folds: int = 2
    fast_mode_seeds: List[int] = field(default_factory=lambda: [42])

    # --- Metadata ---
    campaign_name: str = "AegisQuantumAI_Task8_1_ExperimentalCampaign"

    def __post_init__(self) -> None:
        """Applies fast_mode overrides and ensures large models are included if requested."""
        if self.fast_mode:
            self.max_epochs = self.fast_mode_epochs
            self.n_folds = self.fast_mode_n_folds
            self.seeds = list(self.fast_mode_seeds)
            # Keep only small preset in fast mode
            self.model_presets = ["small"]

        if self.run_large_models:
            for preset in ("large", "research"):
                if preset not in self.model_presets:
                    self.model_presets.append(preset)

        # Always ensure 'base' is included unless overridden
        if not self.fast_mode and "base" not in self.model_presets:
            self.model_presets.insert(0, "base")

        os.makedirs(self.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Active parameters (after fast_mode overrides)
    # ------------------------------------------------------------------

    @property
    def active_n_samples(self) -> Optional[int]:
        """Returns sample cap in fast mode, else None (use all)."""
        return self.fast_mode_n_samples if self.fast_mode else None

    @property
    def active_seeds(self) -> List[int]:
        """Returns active seed list (post-override)."""
        return self.seeds

    @property
    def active_n_folds(self) -> int:
        """Returns active fold count (post-override)."""
        return self.n_folds

    @property
    def active_presets(self) -> List[str]:
        """Returns deduplicated, ordered preset list."""
        seen = set()
        result = []
        for p in self.model_presets:
            if p not in seen:
                seen.add(p)
                result.append(p)
        return result

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Converts config to a JSON-serialisable dictionary."""
        return asdict(self)

    def to_json_file(self, path: str) -> None:
        """Saves config to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CampaignConfig":
        """Reconstructs config from dictionary (skips unknown keys)."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        # Restore list fields that may have been serialised as lists
        for list_field in ("datasets", "model_presets", "seeds", "fast_mode_seeds"):
            if list_field in filtered and not isinstance(filtered[list_field], list):
                filtered[list_field] = list(filtered[list_field])
        return cls(**filtered)

    @classmethod
    def from_json_file(cls, path: str) -> "CampaignConfig":
        """Loads config from a JSON file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Campaign config not found: '{path}'")
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return cls.from_dict(d)

    @classmethod
    def fast(cls, **overrides: Any) -> "CampaignConfig":
        """Convenience constructor: fast mode campaign config with optional overrides."""
        return cls(fast_mode=True, **overrides)
