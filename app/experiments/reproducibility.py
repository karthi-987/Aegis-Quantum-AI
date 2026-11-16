"""
Reproducibility Manager Module for Aegis Quantum AI (Task 6.3 - Module 6).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
IEEE Research Reproducibility Framework:
Enforces deterministic random seed propagation across Python, NumPy, PyTorch CPU/CUDA,
and DataLoader worker processes for IEEE publication-grade research reproducibility.
"""

import random
from typing import Any, Callable, Dict, Optional, Tuple
import numpy as np
import torch

from app.core.logging import logger


class ReproducibilityManager:
    """
    Manages deterministic random seeding and verifies run-to-run output equivalence.
    """

    @staticmethod
    def seed_everything(seed: int = 42, deterministic_cudnn: bool = True) -> int:
        """
        Sets random seeds across Python, NumPy, PyTorch CPU & CUDA.

        Parameters
        ----------
        seed : int, default=42
        deterministic_cudnn : bool, default=True

        Returns
        -------
        int
            The applied random seed.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            if deterministic_cudnn:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

        logger.info(f"[ReproducibilityManager] Seeded all random number generators to {seed}.")
        return seed

    @staticmethod
    def seed_worker(worker_id: int) -> None:
        """
        PyTorch DataLoader worker initialization function for seeding multiprocess data loading.
        """
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    @classmethod
    def verify_reproducibility(
        cls,
        fn: Callable[[], torch.Tensor],
        seed: int = 42,
        num_runs: int = 2,
    ) -> bool:
        """
        Executes a function multiple times under the same seed and asserts output tensor equality.

        Parameters
        ----------
        fn : Callable[[], torch.Tensor]
            Function returning a PyTorch tensor output.
        seed : int, default=42
        num_runs : int, default=2

        Returns
        -------
        bool
            True if all run outputs are identically equal.
        """
        outputs = []
        for run_idx in range(num_runs):
            cls.seed_everything(seed=seed)
            output = fn()
            outputs.append(output)

        first_out = outputs[0]
        for i in range(1, num_runs):
            if not torch.equal(first_out, outputs[i]) and not torch.allclose(first_out, outputs[i], atol=1e-6):
                logger.error(f"[ReproducibilityManager] Reproducibility check failed on run {i+1}!")
                return False

        logger.info(f"[ReproducibilityManager] Reproducibility verified across {num_runs} runs with seed {seed}.")
        return True
