"""
Experiment Utilities Module for Aegis Quantum AI (Task 5.2).

Provides run ID generation, timestamp formatting, safe JSON serialization, version collection,
and path handling utilities.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Dict, Any, Union, Optional
import numpy as np
import torch

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


def generate_run_id(prefix: str = "RUN") -> str:
    """
    Generates unique run ID string based on timestamp and random hash.

    Parameters
    ----------
    prefix : str, default='RUN'

    Returns
    -------
    str
        Run ID string.
    """
    now_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    rand_hex = os.urandom(2).hex().upper()
    return f"{prefix}_{now_str}_{rand_hex}"


def generate_timestamp_str() -> str:
    """Returns ISO format UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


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


def collect_system_versions() -> Dict[str, str]:
    """
    Collects installed framework versions (PyTorch, CUDA, Python, OS, NumPy, Pandas).

    Returns
    -------
    Dict[str, str]
    """
    import numpy as np
    import pandas as pd

    return {
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "os_platform": sys.platform,
    }


def ensure_dir(dir_path: Union[str, Path]) -> str:
    """Ensures directory exists and returns absolute path string."""
    abs_path = os.path.abspath(dir_path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path
