"""
Sampling System for Aegis Quantum AI (Task 4.2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
How Balanced Sampling Improves Cybersecurity Threat Detection on Imbalanced Datasets:
Cybersecurity datasets (e.g. NSL-KDD, CICIDS2017, UNSW-NB15) suffer from extreme class imbalance, where benign network
traffic constitutes >95% of records while critical attack vectors (e.g., U2R, R2L, zero-day exploits) account for <1%.
Unbalanced training causes deep models to collapse into predicting the majority class.
Class-weighted sampling (WeightedRandomSampler) oversamples rare threat classes during batch formation so gradients
receive balanced loss signals per epoch.
"""

from typing import Dict, Any, Optional
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler
from app.training.data.dataset import AegisDataset
from app.core.logging import logger


class BalancedSamplerFactory:
    """
    Balanced Sampler Factory for Imbalanced Datasets.

    Computes inverse class frequencies and constructs a PyTorch WeightedRandomSampler.
    """

    @staticmethod
    def create_balanced_sampler(
        dataset: AegisDataset,
        replacement: bool = True,
    ) -> WeightedRandomSampler:
        """
        Creates a WeightedRandomSampler that balances class representation per mini-batch.

        Parameters
        ----------
        dataset : AegisDataset
            Target dataset instance.
        replacement : bool, default=True
            Whether to sample with replacement.

        Returns
        -------
        WeightedRandomSampler
            Instantiated PyTorch sampler.
        """
        class_counts = dataset.get_class_counts()
        total_samples = len(dataset)

        # Class weights W_c = total_samples / (num_classes * N_c)
        num_classes = dataset.num_classes
        class_weights = {}
        for c, count in class_counts.items():
            class_weights[c] = total_samples / (num_classes * max(count, 1))

        # Sample weights w_i = W_{y_i}
        sample_weights = np.array([class_weights[int(label)] for label in dataset.labels], dtype=np.float64)
        sample_weights_tensor = torch.from_numpy(sample_weights).to(dtype=torch.double)

        sampler = WeightedRandomSampler(
            weights=sample_weights_tensor,
            num_samples=total_samples,
            replacement=replacement,
        )

        logger.debug(
            f"[BalancedSamplerFactory] Created WeightedRandomSampler for dataset size={total_samples} "
            f"across {num_classes} classes."
        )

        return sampler
