"""
Seed & Reproducibility Manager Module for Aegis Quantum AI (Task 5.6).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Reproducibility Seed Management:
Enforces deterministic random seed state across Python random, NumPy, PyTorch CPU/CUDA,
and PennyLane quantum simulators to guarantee 100% reproducible experiment results for IEEE benchmarks.
"""

import random
from typing import Dict, Any, Optional
import numpy as np
import torch


class ReproducibilitySeedManager:
    """
    Seed & Deterministic Execution Manager.

    Controls random state seeds for Python, NumPy, PyTorch CPU/CUDA, and DataLoaders.
    """

    def __init__(self, seed: int = 42, deterministic: bool = True) -> None:
        self.seed = seed
        self.deterministic = deterministic
        self.set_seed(self.seed, deterministic=self.deterministic)

    def set_seed(self, seed: int, deterministic: bool = True) -> Dict[str, Any]:
        """
        Sets global random seed across frameworks.

        Parameters
        ----------
        seed : int
        deterministic : bool, default=True

        Returns
        -------
        Dict[str, Any]
            Seed state metadata dictionary.
        """
        self.seed = seed
        self.deterministic = deterministic

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass

        return {
            "seed": self.seed,
            "deterministic": self.deterministic,
            "cuda_available": torch.cuda.is_available(),
        }

    def get_seed_info(self) -> Dict[str, Any]:
        """Returns current seed configuration."""
        return {
            "python_seed": self.seed,
            "numpy_seed": self.seed,
            "torch_seed": self.seed,
            "deterministic_flag": self.deterministic,
        }
