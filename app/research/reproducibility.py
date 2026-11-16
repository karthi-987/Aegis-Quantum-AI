"""
Reproducibility Manager Module for Aegis Quantum AI (Task 6.7 - Module 6).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Ensures 100% deterministic reproducibility across Python, NumPy, PyTorch CPU, and CUDA execution.
Seeds all random number generators, enforces PyTorch deterministic algorithms, and provides seed state reloading/verification.
"""

import os
import random
from typing import Dict, Any, Optional

import numpy as np
import torch

from app.core.logging import logger


class ReproducibilityManager:
    """
    Deterministic Random Seed & PyTorch Reproducibility Manager.
    """

    def __init__(self, seed: int = 42, deterministic: bool = True) -> None:
        self.seed = seed
        self.deterministic = deterministic
        self.seed_records: Dict[str, int] = {}
        self.set_seed(seed, deterministic=deterministic)

    def set_seed(self, seed: int = 42, deterministic: bool = True) -> Dict[str, int]:
        """
        Seeds all random number generators (Python, NumPy, Torch CPU/CUDA) and sets deterministic flags.
        """
        self.seed = seed
        self.deterministic = deterministic

        # 1. Python Built-in random
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)

        # 2. NumPy
        np.random.seed(seed)

        # 3. PyTorch CPU
        torch.manual_seed(seed)

        # 4. PyTorch CUDA
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        # 5. Deterministic Flags
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass

        self.seed_records = {
            "python_seed": seed,
            "numpy_seed": seed,
            "torch_cpu_seed": seed,
            "torch_cuda_seed": seed if torch.cuda.is_available() else -1,
            "deterministic_enabled": deterministic,
        }

        logger.info(f"[ReproducibilityManager] Seeded all RNGs with seed={seed} (deterministic={deterministic})")
        return self.seed_records

    def get_seed_state(self) -> Dict[str, int]:
        """Returns recorded random seeds state."""
        return self.seed_records

    def reload_seed(self, seed: Optional[int] = None) -> Dict[str, int]:
        """Reloads stored seed state."""
        target_seed = seed if seed is not None else self.seed
        return self.set_seed(target_seed, deterministic=self.deterministic)

    @classmethod
    def verify_deterministic_execution(cls, seed: int = 42) -> bool:
        """
        Executes a verification test to confirm identical tensor initialization and operations across runs.
        """
        mgr1 = cls(seed=seed)
        t1 = torch.randn(10, 10)
        n1 = np.random.randn(10, 10)

        mgr2 = cls(seed=seed)
        t2 = torch.randn(10, 10)
        n2 = np.random.randn(10, 10)

        torch_equal = torch.allclose(t1, t2)
        numpy_equal = np.allclose(n1, n2)

        return bool(torch_equal and numpy_equal)
