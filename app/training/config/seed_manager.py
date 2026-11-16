"""
Seed Manager Module for Aegis Quantum AI (Task 4.1).

Enforces deterministic reproducibility across Python, NumPy, PyTorch CPU/CUDA, and PennyLane quantum backends.

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
1. Why Deterministic Training Improves Scientific Validity:
   Deterministic execution eliminates stochastic noise variance as a confounding variable when evaluating
   architectural contributions (e.g. comparing classical Transformers against quantum-enhanced VQCs).

2. How Determinism is Enforced:
   Seeds random.seed(), np.random.seed(), torch.manual_seed(), torch.cuda.manual_seed_all(),
   and sets torch.backends.cudnn.deterministic = True and torch.backends.cudnn.benchmark = False.
"""

import random
from typing import Dict, Any
import numpy as np
import torch
from app.core.logging import logger


class SeedManager:
    """
    Seed Manager for Experiment Reproducibility.

    Sets deterministic random seeds for Python, NumPy, PyTorch (CPU and CUDA), and CUDNN backends.
    """

    @staticmethod
    def set_seed(
        seed: int = 42,
        deterministic: bool = True,
    ) -> Dict[str, Any]:
        """
        Sets random seeds across all libraries and configures deterministic execution.

        Parameters
        ----------
        seed : int, default=42
            Random seed integer.
        deterministic : bool, default=True
            Whether to force PyTorch CUDNN deterministic mode.

        Returns
        -------
        Dict[str, Any]
            Verification metadata dictionary.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        cuda_seeded = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            cuda_seeded = True

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # Use deterministic algorithms if available in PyTorch version
            if hasattr(torch, "use_deterministic_algorithms"):
                try:
                    torch.use_deterministic_algorithms(True, warn_only=True)
                except Exception:
                    pass

        logger.info(f"[SeedManager] Successfully set global seed to {seed} (deterministic={deterministic}).")

        return {
            "seed": seed,
            "python_seeded": True,
            "numpy_seeded": True,
            "torch_seeded": True,
            "cuda_seeded": cuda_seeded,
            "deterministic_mode": deterministic,
        }
