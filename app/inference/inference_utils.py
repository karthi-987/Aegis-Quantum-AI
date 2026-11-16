"""
Inference Utilities Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Cross-cutting Inference Utilities:
Provides deterministic seed management, device detection (CPU / CUDA / Quantum simulator),
high-precision wall-clock latency timing, batch splitting, and JSON-safe serialization.
"""

import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Generator
import numpy as np
import torch

from app.core.logging import logger


def set_inference_seed(seed: int = 42) -> None:
    """
    Sets random seed across Python, NumPy, and PyTorch for deterministic inference.

    Parameters
    ----------
    seed : int, default=42
        Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.debug(f"[InferenceUtils] Inference seed set to {seed}.")


def detect_device(requested: str = "auto") -> torch.device:
    """
    Detects and returns optimal PyTorch compute device.

    Parameters
    ----------
    requested : str, default='auto'
        Target device: 'auto', 'cpu', 'cuda', 'cuda:0', etc.

    Returns
    -------
    torch.device
        Instantiated target device.
    """
    req_clean = requested.strip().lower()
    if req_clean == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif req_clean.startswith("cuda"):
        if not torch.cuda.is_available():
            logger.warning("[InferenceUtils] CUDA requested but not available. Falling back to CPU.")
            device = torch.device("cpu")
        else:
            device = torch.device(requested)
    else:
        device = torch.device("cpu")

    return device


class LatencyTimer:
    """
    High-precision wall-clock latency timer.

    Context Manager usage:
        with LatencyTimer() as timer:
            model(x)
        print(f"Latency: {timer.elapsed_ms:.3f} ms")
    """

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "LatencyTimer":
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.end_time = time.perf_counter()
        self.elapsed_ms = (self.end_time - self.start_time) * 1000.0


def batch_splitter(
    data: Any,
    batch_size: int = 32,
) -> Generator[Any, None, None]:
    """
    Splits array, tensor, or list data into mini-batches.

    Parameters
    ----------
    data : Any
        Input array, list, or PyTorch tensor.
    batch_size : int, default=32
        Batch size chunk length.

    Yields
    ------
    Any
        Mini-batch chunk.
    """
    n_samples = len(data)
    for idx in range(0, n_samples, batch_size):
        yield data[idx : idx + batch_size]


def safe_json_serialize(obj: Any) -> Any:
    """
    Recursively coerces NumPy/PyTorch scalar and tensor types to JSON-serializable Python types.

    Parameters
    ----------
    obj : Any

    Returns
    -------
    Any
        JSON-serializable equivalent.
    """
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    elif isinstance(obj, dict):
        return {str(k): safe_json_serialize(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [safe_json_serialize(item) for item in obj]
    return obj
