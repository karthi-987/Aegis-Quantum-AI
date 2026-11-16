"""
Evaluation Utilities Module for Aegis Quantum AI (Tasks 4.6 + 6.5 - Module 9).

Provides validation, device detection, entropy calculation, metric aggregation,
bootstrap sampling, normalization, ranking, and result serialization helpers.
"""

from pathlib import Path
import json
import math
import os
from typing import Dict, Any, List, Union, Tuple, Optional
import numpy as np
import torch


def ensure_dir(dir_path: Union[str, Path]) -> str:
    """Ensures directory exists and returns absolute path string."""
    abs_path = os.path.abspath(dir_path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divides numerator by denominator, returning default on zero division.
    """
    if denominator == 0.0 or math.isnan(denominator):
        return default
    val = numerator / denominator
    return default if math.isnan(val) else float(val)


def validate_probabilities(probabilities: np.ndarray) -> None:
    """
    Validates probability distribution shape and bounds [0.0, 1.0].
    """
    if not isinstance(probabilities, np.ndarray):
        probabilities = np.array(probabilities)

    if probabilities.size == 0:
        raise ValueError("Probabilities array cannot be empty.")

    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("Probabilities must be bounded within [0.0, 1.0].")

    # Check sum to ~1.0 for multiclass distributions
    if probabilities.ndim == 2 and probabilities.shape[1] > 1:
        row_sums = np.sum(probabilities, axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-2):
            raise ValueError("Row probabilities must sum to 1.0.")


def validate_predictions_and_targets(predictions: np.ndarray, targets: np.ndarray) -> None:
    """
    Validates prediction and target arrays.
    """
    preds = np.array(predictions)
    targs = np.array(targets)

    if len(preds) != len(targs):
        raise ValueError(f"Length mismatch between predictions ({len(preds)}) and targets ({len(targs)}).")

    if len(preds) == 0:
        raise ValueError("Predictions and targets arrays cannot be empty.")


def calculate_entropy(probabilities: np.ndarray) -> np.ndarray:
    """
    Calculates per-sample Shannon entropy from probability distributions.
    """
    probs = np.clip(probabilities, 1e-12, 1.0)
    if probs.ndim == 1:
        probs = np.column_stack([1.0 - probs, probs])
    entropy = -np.sum(probs * np.log(probs), axis=1)
    return entropy


def get_evaluation_device(requested_device: Optional[str] = None) -> torch.device:
    """
    Resolves execution device for PyTorch model evaluation.
    """
    if requested_device:
        if "cuda" in requested_device and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# Task 6.5 Utilities & Helpers
# ============================================================================

def bootstrap_sampling(
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: Optional[np.ndarray] = None,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """
    Generates bootstrap resampled target, prediction, and probability tuples.
    """
    np.random.seed(seed)
    n_samples = len(targets)
    bootstraps = []

    for _ in range(n_bootstraps):
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        boot_targets = targets[indices]
        boot_preds = predictions[indices]
        boot_probs = probabilities[indices] if probabilities is not None else None
        bootstraps.append((boot_targets, boot_preds, boot_probs))

    return bootstraps


def aggregate_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Aggregates a list of metric dictionaries into mean, std, min, max, median, p25, p75.
    """
    if not metrics_list:
        return {}

    aggregated = {}
    keys = list(metrics_list[0].keys())

    for k in keys:
        vals = [float(m[k]) for m in metrics_list if k in m and not math.isnan(m[k])]
        if vals:
            arr = np.array(vals)
            aggregated[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "median": float(np.median(arr)),
                "p25": float(np.percentile(arr, 25)),
                "p75": float(np.percentile(arr, 75)),
            }
        else:
            aggregated[k] = {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0}

    return aggregated


def normalize_scores(scores: Union[List[float], np.ndarray], method: str = "minmax") -> np.ndarray:
    """
    Normalizes numerical scores using minmax or zscore.
    """
    arr = np.array(scores, dtype=np.float64)
    if len(arr) == 0:
        return arr

    if method == "minmax":
        min_v, max_v = np.min(arr), np.max(arr)
        if max_v == min_v:
            return np.zeros_like(arr)
        return (arr - min_v) / (max_v - min_v)
    elif method == "zscore":
        std_v = np.std(arr)
        if std_v == 0:
            return np.zeros_like(arr)
        return (arr - np.mean(arr)) / std_v

    return arr


def rank_scores(scores: Union[List[float], np.ndarray], reverse: bool = True) -> np.ndarray:
    """
    Computes 1-based ranks for a list of scores. Higher score = Rank 1 if reverse=True.
    """
    arr = np.array(scores, dtype=np.float64)
    if reverse:
        order = np.argsort(-arr)
    else:
        order = np.argsort(arr)

    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(arr) + 1)
    return ranks


def result_serialization(obj: Any) -> Any:
    """
    Recursively converts NumPy, PyTorch, and Path objects into JSON-serializable types.
    """
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    elif isinstance(obj, (Path, os.PathLike)):
        return str(obj)
    elif isinstance(obj, dict):
        return {str(k): result_serialization(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [result_serialization(v) for v in obj]
    elif hasattr(obj, "__dict__"):
        return result_serialization(obj.__dict__)
    return obj
