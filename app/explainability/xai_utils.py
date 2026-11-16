"""
XAI Utilities Module for Aegis Quantum AI XAI Framework (Task 7.1).

Provides tensor/numpy conversions, score normalization, feature ranking, thresholding,
timing context managers, input hashing, safe JSON formatting, random seed control,
device utilities, and array validation helpers.
"""

from contextlib import contextmanager
import functools
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import List, Tuple, Dict, Any, Optional, Union, Callable
import numpy as np
import torch


def ensure_dir(dir_path: Union[str, Path]) -> str:
    """Ensures target directory exists and returns absolute path string."""
    abs_path = os.path.abspath(dir_path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


def sanitize_path(file_path: str) -> str:
    """Sanitizes filepath string into safe absolute path."""
    return os.path.abspath(file_path)


def to_numpy(tensor_or_array: Any) -> np.ndarray:
    """
    Converts PyTorch Tensor, list, or NumPy array to NumPy ndarray.

    Parameters
    ----------
    tensor_or_array : Any

    Returns
    -------
    np.ndarray
    """
    if isinstance(tensor_or_array, torch.Tensor):
        return tensor_or_array.detach().cpu().numpy()
    elif isinstance(tensor_or_array, (list, tuple)):
        return np.array(tensor_or_array)
    return np.asarray(tensor_or_array)


def to_tensor(
    array_or_tensor: Any,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Converts NumPy array, list, or Tensor to PyTorch Tensor on target device.

    Parameters
    ----------
    array_or_tensor : Any
    device : str, default='cpu'
    dtype : torch.dtype, default=torch.float32

    Returns
    -------
    torch.Tensor
    """
    if isinstance(array_or_tensor, torch.Tensor):
        return array_or_tensor.to(device=device, dtype=dtype)
    return torch.tensor(to_numpy(array_or_tensor), device=device, dtype=dtype)


def normalize_importance_scores(scores: Union[np.ndarray, List[float], Dict[str, float]], eps: float = 1e-12) -> np.ndarray:
    """
    Normalizes importance scores to sum to 1.0.

    Parameters
    ----------
    scores : Union[np.ndarray, List[float], Dict[str, float]]
    eps : float, default=1e-12

    Returns
    -------
    np.ndarray
        Normalized non-negative importance scores.
    """
    if isinstance(scores, dict):
        scores_arr = np.array(list(scores.values()), dtype=np.float64)
    else:
        scores_arr = np.array(scores, dtype=np.float64)

    scores_abs = np.abs(scores_arr)
    total = np.sum(scores_abs)
    if total < eps:
        return np.ones_like(scores_abs) / max(len(scores_abs), 1)
    return scores_abs / total


def normalize_feature_importance(importance: Union[np.ndarray, Dict[str, float]], eps: float = 1e-12) -> np.ndarray:
    """Alias for normalize_importance_scores."""
    return normalize_importance_scores(importance, eps=eps)


def rank_importance_scores(
    scores: Union[np.ndarray, List[float], Dict[str, float]],
    feature_names: Optional[List[str]] = None,
) -> List[Tuple[str, float]]:
    """
    Ranks feature importance scores in descending order.

    Parameters
    ----------
    scores : Union[np.ndarray, List[float], Dict[str, float]]
    feature_names : Optional[List[str]], default=None

    Returns
    -------
    List[Tuple[str, float]]
        Sorted list of (feature_name, importance_score) tuples.
    """
    if isinstance(scores, dict):
        names = list(scores.keys())
        values = np.array(list(scores.values()), dtype=np.float64)
    else:
        values = np.array(scores, dtype=np.float64)
        names = feature_names or [f"feature_{i}" for i in range(len(values))]

    if len(names) != len(values):
        names = [f"feature_{i}" for i in range(len(values))]

    norm_scores = normalize_importance_scores(values)
    ranked_indices = np.argsort(norm_scores)[::-1]

    return [(names[i], round(float(norm_scores[i]), 4)) for i in ranked_indices]


def rank_features(
    scores: Union[np.ndarray, List[float], Dict[str, float]],
    feature_names: Optional[List[str]] = None,
) -> List[Tuple[str, float]]:
    """Alias for rank_importance_scores."""
    return rank_importance_scores(scores, feature_names=feature_names)


def extract_top_k_features(
    scores: Union[np.ndarray, List[float], Dict[str, float]],
    feature_names: Optional[List[str]] = None,
    k: int = 10,
) -> List[Tuple[str, float]]:
    """Extracts top-k features and their normalized importance scores."""
    ranked = rank_importance_scores(scores, feature_names=feature_names)
    return ranked[:k]


def top_k_extraction(
    scores: Union[np.ndarray, List[float], Dict[str, float]],
    feature_names: Optional[List[str]] = None,
    k: int = 10,
) -> List[Tuple[str, float]]:
    """Alias for extract_top_k_features."""
    return extract_top_k_features(scores, feature_names=feature_names, k=k)


def threshold_importance(
    scores: Union[np.ndarray, Dict[str, float]],
    threshold: float = 0.01,
) -> Dict[str, float]:
    """Filters out features whose normalized importance score is below a threshold."""
    if isinstance(scores, dict):
        norm_scores = normalize_importance_scores(list(scores.values()))
        names = list(scores.keys())
    else:
        norm_scores = normalize_importance_scores(scores)
        names = [f"feature_{i}" for i in range(len(norm_scores))]

    return {names[i]: float(norm_scores[i]) for i in range(len(names)) if norm_scores[i] >= threshold}


def validate_feature_names(feature_names: Optional[List[str]], num_features: int) -> List[str]:
    """Validates or generates feature name list."""
    if feature_names is None or len(feature_names) != num_features:
        return [f"feature_{i}" for i in range(num_features)]
    return list(feature_names)


def check_array_validity(arr: Any) -> Tuple[bool, List[str]]:
    """Checks if array/tensor contains NaN or Infinity values."""
    np_arr = to_numpy(arr)
    errors = []
    if np.isnan(np_arr).any():
        errors.append("Array contains NaN values.")
    if np.isinf(np_arr).any():
        errors.append("Array contains Infinity values.")
    return len(errors) == 0, errors


def hash_array(arr: Any) -> str:
    """Computes SHA-256 hash string for an array or tensor."""
    np_arr = to_numpy(arr)
    return hashlib.sha256(np_arr.tobytes()).hexdigest()


def hash_dict(d: Dict[str, Any]) -> str:
    """Computes SHA-256 hash string for a dictionary."""
    s = safe_json_dumps(d)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def hash_model_input(model: Any, input_data: Any, method: str = "default") -> str:
    """Hashes model type, input array, and method for cache keys."""
    m_name = type(model).__name__
    arr_hash = hash_array(input_data) if hasattr(input_data, "__len__") else str(input_data)
    combined = f"{m_name}:{method}:{arr_hash}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


@contextmanager
def timer(label: str = "Operation"):
    """Context manager for measuring execution time in seconds."""
    start = time.perf_counter()
    res = {"elapsed": 0.0}
    try:
        yield res
    finally:
        elapsed = time.perf_counter() - start
        res["elapsed"] = elapsed


def time_execution(func: Callable) -> Callable:
    """Decorator measuring execution time of a function."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        if isinstance(result, tuple):
            return result + (elapsed,)
        return result

    return wrapper


def safe_json_dumps(obj: Any, indent: Optional[int] = None) -> str:
    """Safely dumps object containing NumPy/PyTorch types to JSON string."""

    def _default_encoder(o):
        if isinstance(o, (np.ndarray, np.generic)):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().numpy().tolist()
        if hasattr(o, "to_dict"):
            return o.to_dict()
        return str(o)

    return json.dumps(obj, default=_default_encoder, indent=indent)


def safe_json_loads(json_str: str) -> Any:
    """Loads JSON string safely into Python dict/list."""
    return json.loads(json_str)


def set_seed(seed: int = 42) -> None:
    """Sets random seeds across Python random, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_str: Optional[str] = None) -> torch.device:
    """Resolves PyTorch torch.device object."""
    if device_str:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(data: Any, device: Union[str, torch.device]) -> Any:
    """Recursively moves tensors in data structures to target PyTorch device."""
    target_device = get_device(str(device))
    if isinstance(data, torch.Tensor):
        return data.to(target_device)
    elif isinstance(data, dict):
        return {k: to_device(v, target_device) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)([to_device(x, target_device) for x in data])
    return data
