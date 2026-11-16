"""
Optimization Utilities Module for Aegis Quantum AI (Task 4.5).

Provides helper utilities for overfitting detection, moving averages, RAM/VRAM queries, and efficiency calculation.
"""

from typing import List, Dict, Any, Optional
import numpy as np
import torch

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


def detect_overfitting(
    train_losses: List[float],
    val_losses: List[float],
    window: int = 3,
    threshold: float = 0.05,
) -> bool:
    """
    Detects if validation loss is consistently diverging upwards while training loss decreases.

    Parameters
    ----------
    train_losses : List[float]
    val_losses : List[float]
    window : int, default=3
        Number of recent epochs to examine.
    threshold : float, default=0.05
        Divergence slope threshold.

    Returns
    -------
    bool
        True if overfitting divergence is detected, False otherwise.
    """
    if len(train_losses) < window or len(val_losses) < window:
        return False

    recent_train = train_losses[-window:]
    recent_val = val_losses[-window:]

    # Check if train loss is decreasing while val loss is increasing
    train_diff = recent_train[-1] - recent_train[0]
    val_diff = recent_val[-1] - recent_val[0]

    if train_diff <= 0.0 and val_diff >= threshold:
        return True

    return False


def moving_average(values: List[float], window_size: int = 3) -> List[float]:
    """
    Computes simple moving average over list of scalar values.

    Parameters
    ----------
    values : List[float]
    window_size : int, default=3

    Returns
    -------
    List[float]
        Smoothed values list.
    """
    if not values:
        return []

    if window_size <= 1 or len(values) < window_size:
        return [float(v) for v in values]

    ret = np.convolve(values, np.ones(window_size) / window_size, mode="valid")
    return [round(float(v), 4) for v in ret]


def get_memory_usage() -> Dict[str, float]:
    """
    Queries current host CPU RAM and CUDA GPU VRAM footprints.

    Returns
    -------
    Dict[str, float]
        Memory usage dictionary in Megabytes (MB).
    """
    cpu_ram_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 2) if HAS_PSUTIL else 0.0
    gpu_allocated_mb = 0.0
    gpu_reserved_mb = 0.0

    if torch.cuda.is_available():
        gpu_allocated_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
        gpu_reserved_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)

    return {
        "cpu_ram_mb": cpu_ram_mb,
        "gpu_allocated_mb": gpu_allocated_mb,
        "gpu_reserved_mb": gpu_reserved_mb,
    }


def calculate_training_efficiency(throughput: float, peak_mem_mb: float) -> float:
    """
    Calculates training efficiency score (throughput / memory).

    Parameters
    ----------
    throughput : float
        Samples processed per second.
    peak_mem_mb : float
        Peak memory consumption in MB.

    Returns
    -------
    float
        Efficiency index.
    """
    if peak_mem_mb <= 0:
        return 0.0
    return round(float(throughput / peak_mem_mb), 4)
