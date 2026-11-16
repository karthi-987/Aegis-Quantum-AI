"""
Dataset Statistics Calculator for Aegis Quantum AI (Task 4.2).

Calculates sample counts, feature statistics, class distributions, and memory footprints.
"""

from typing import Dict, Any
import numpy as np
from app.training.data.dataset import AegisDataset


class DatasetStatisticsCalculator:
    """
    Dataset Statistics Calculator.

    Extracts descriptive statistics and class balance metrics from AegisDataset instances.
    """

    @staticmethod
    def calculate_statistics(dataset: AegisDataset) -> Dict[str, Any]:
        """
        Computes feature means, standard deviations, class distribution ratios, and dataset memory metrics.

        Parameters
        ----------
        dataset : AegisDataset

        Returns
        -------
        Dict[str, Any]
            Statistics metadata dictionary.
        """
        feats = dataset.features
        labels = dataset.labels

        num_samples, num_features = feats.shape

        means = np.mean(feats, axis=0).tolist()
        stds = np.std(feats, axis=0).tolist()
        missing_count = int(np.isnan(feats).sum())

        class_counts = dataset.get_class_counts()
        total_count = sum(class_counts.values())

        label_balance_ratio = {
            cls: round(count / total_count, 4) for cls, count in class_counts.items()
        }

        memory_bytes = feats.nbytes + labels.nbytes
        memory_mb = round(memory_bytes / (1024 * 1024), 4)

        return {
            "num_samples": num_samples,
            "num_features": num_features,
            "num_classes": dataset.num_classes,
            "class_counts": class_counts,
            "label_balance_ratio": label_balance_ratio,
            "feature_means": [round(float(m), 4) for m in means],
            "feature_stds": [round(float(s), 4) for s in stds],
            "missing_values": missing_count,
            "memory_usage_mb": memory_mb,
            "dataset_size_bytes": memory_bytes,
            "dataset_hash": dataset.get_dataset_hash(),
        }
