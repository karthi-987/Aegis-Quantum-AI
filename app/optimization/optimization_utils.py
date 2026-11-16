"""
Optimization Utilities Module for Aegis Quantum AI (Tasks 5.3 + 6.4).

Provides parameter validation, sampling utilities, random seed management,
safe JSON serialization, directory management, parallel execution helpers, and statistics.
"""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
from typing import Dict, Any, Union, Optional, List, Tuple
import numpy as np
import torch


def set_optimization_seed(seed: int = 42) -> None:
    """
    Sets global random seeds across Python, NumPy, and PyTorch for deterministic trial execution.

    Parameters
    ----------
    seed : int, default=42
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_search_space(space_dict: Dict[str, Any]) -> None:
    """
    Validates range and choice boundaries in hyperparameter search space.

    Parameters
    ----------
    space_dict : Dict[str, Any]

    Raises
    ------
    ValueError
        If parameter boundaries are invalid.
    """
    if "learning_rate" in space_dict:
        lr_range = space_dict["learning_rate"]
        if isinstance(lr_range, (list, tuple)) and len(lr_range) == 2:
            if lr_range[0] <= 0 or lr_range[1] <= lr_range[0]:
                raise ValueError(f"Invalid learning_rate range: {lr_range}.")

    if "batch_size" in space_dict:
        bs = space_dict["batch_size"]
        if isinstance(bs, (list, tuple)):
            if any(b <= 0 for b in bs):
                raise ValueError(f"Invalid batch_size choices: {bs}.")


def safe_json_serialize(obj: Any) -> Any:
    """
    Recursively converts NumPy, PyTorch, and Path objects into JSON-serializable types.

    Parameters
    ----------
    obj : Any

    Returns
    -------
    Any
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
        return {str(k): safe_json_serialize(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [safe_json_serialize(v) for v in obj]
    elif hasattr(obj, "__dict__"):
        return safe_json_serialize(obj.__dict__)
    return obj


def ensure_dir(dir_path: Union[str, Path]) -> str:
    """Ensures directory exists and returns absolute path string."""
    abs_path = os.path.abspath(dir_path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


# ============================================================================
# Task 6.4 Utilities & Helpers
# ============================================================================

def sample_parameter_value(param_name: str, domain: Any) -> Any:
    """
    Samples a single parameter value given its domain definition.
    Domain can be:
    - List of choices (categorical/discrete)
    - Tuple (min, max) continuous or (min, max, log_scale_bool)
    - Single value (fixed parameter)
    """
    if isinstance(domain, list):
        return random.choice(domain)
    elif isinstance(domain, tuple):
        if len(domain) == 2:
            low, high = float(domain[0]), float(domain[1])
            is_log = param_name in ("learning_rate", "weight_decay") or (low > 0 and high / low >= 100)
        elif len(domain) == 3:
            low, high = float(domain[0]), float(domain[1])
            is_log = bool(domain[2])
        else:
            return domain[0]

        if is_log and low > 0:
            log_low = math.log(low)
            log_high = math.log(high)
            val = math.exp(random.uniform(log_low, log_high))
        else:
            val = random.uniform(low, high)
        return float(val)
    return domain


def compute_statistics(values: List[float]) -> Dict[str, float]:
    """
    Computes statistical metrics (mean, std, min, max, median, p25, p75) for a list of numerical values.
    """
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "count": 0,
        }

    arr = np.array(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "count": len(values),
    }


def compute_pareto_front(trial_records: List[Dict[str, Any]], metric_keys: List[str], directions: List[str]) -> List[Dict[str, Any]]:
    """
    Computes Pareto-optimal non-dominated trials for multi-objective optimization.

    Parameters
    ----------
    trial_records : List[Dict[str, Any]]
        List of trial dictionary records.
    metric_keys : List[str]
        Metric names to evaluate (e.g., ['val_loss', 'latency']).
    directions : List[str]
        Direction per metric ('minimize' or 'maximize').

    Returns
    -------
    List[Dict[str, Any]]
        List of Pareto-optimal trial records.
    """
    if not trial_records:
        return []

    pareto_front = []
    for i, t_a in enumerate(trial_records):
        dominated = False
        vals_a = [float(t_a.get(m, 0.0)) for m in metric_keys]

        for j, t_b in enumerate(trial_records):
            if i == j:
                continue
            vals_b = [float(t_b.get(m, 0.0)) for m in metric_keys]

            # Check if t_b dominates t_a
            better_or_equal = True
            strictly_better = False

            for v_a, v_b, d in zip(vals_a, vals_b, directions):
                if d == "minimize":
                    if v_b > v_a:
                        better_or_equal = False
                    if v_b < v_a:
                        strictly_better = True
                else:  # maximize
                    if v_b < v_a:
                        better_or_equal = False
                    if v_b > v_a:
                        strictly_better = True

            if better_or_equal and strictly_better:
                dominated = True
                break

        if not dominated:
            pareto_front.append(t_a)

    return pareto_front
