"""
Experiment Utilities Module for Aegis Quantum AI (Tasks 5.6 + 6.3).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Experiment Utilities & Helpers:
Provides directory creation, SHA256/MD5 hashing, ISO-8601 timestamps, UUID/ID formatting,
safe JSON serialization, and experiment directory validation.
"""

import hashlib
import json
import os
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import numpy as np

from app.core.logging import logger


# ============================================================================
# Core utility functions (Task 6.3)
# ============================================================================

def generate_experiment_id(prefix: str = "EXP", index: Optional[int] = None) -> str:
    """
    Generates formatted experiment ID string (e.g. 'EXP0001' or 'EXP_a1b2c3d4').

    Parameters
    ----------
    prefix : str, default='EXP'
    index : Optional[int], default=None

    Returns
    -------
    str
    """
    if index is not None:
        return f"{prefix}{index:04d}"
    short_uuid = uuid.uuid4().hex[:8]
    return f"{prefix}_{short_uuid}"


def get_utc_timestamp() -> str:
    """Returns ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def compute_file_hash(filepath: str, algorithm: str = "sha256") -> str:
    """
    Computes cryptographic hash (sha256 or md5) for a file.
    """
    if not os.path.exists(filepath):
        return ""

    hasher = hashlib.sha256() if algorithm == "sha256" else hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dict_hash(d: Dict[str, Any], algorithm: str = "sha256") -> str:
    """
    Computes cryptographic hash for a dictionary.
    """
    json_str = json.dumps(safe_json_serialize(d), sort_keys=True)
    hasher = hashlib.sha256() if algorithm == "sha256" else hashlib.md5()
    hasher.update(json_str.encode("utf-8"))
    return hasher.hexdigest()


def ensure_experiment_dir(path: str) -> str:
    """Ensures directory exists and returns absolute path."""
    abs_path = os.path.abspath(path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


def validate_experiment_dir_structure(exp_dir: str) -> bool:
    """
    Validates standard experiment subdirectories.
    """
    required_subdirs = ["config", "logs", "metrics", "checkpoints", "plots", "reports", "predictions"]
    for s in required_subdirs:
        if not os.path.isdir(os.path.join(exp_dir, s)):
            return False
    return True


def safe_json_serialize(obj: Any) -> Any:
    """
    Recursively converts NumPy and PyTorch objects to JSON-serializable Python types.
    """
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif hasattr(obj, "detach"):  # PyTorch Tensor
        return obj.detach().cpu().numpy().tolist()
    elif isinstance(obj, dict):
        return {str(k): safe_json_serialize(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [safe_json_serialize(item) for item in obj]
    return str(obj) if not isinstance(obj, (int, float, bool, str, type(None))) else obj


# ============================================================================
# Backward-compatibility aliases for Task 5.6
# ============================================================================

ensure_dir = ensure_experiment_dir
safe_serialize_json = safe_json_serialize


def validate_experiment_id(exp_id: str) -> bool:
    """Legacy helper validating experiment ID string format."""
    return isinstance(exp_id, str) and len(exp_id) > 0


def safe_load_json(filepath: str) -> dict:
    """Legacy helper loading JSON file safely."""
    if not os.path.exists(filepath):
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def compress_artifact_dir(source_dir: str, zip_path: Optional[str] = None) -> str:
    """
    Compresses a directory into a ZIP archive.

    Parameters
    ----------
    source_dir : str
        Directory to compress.
    zip_path : Optional[str], default=None
        Target zip file path. Defaults to source_dir + '.zip'.

    Returns
    -------
    str
        Path to created zip file.
    """
    target_zip = zip_path or f"{os.path.abspath(source_dir)}.zip"
    with zipfile.ZipFile(target_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(source_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, source_dir)
                zipf.write(file_path, arcname)
    return target_zip


def pretty_print_metadata(meta: Dict[str, Any]) -> str:
    """
    Formats metadata dictionary as a readable multi-line string.

    Parameters
    ----------
    meta : Dict[str, Any]

    Returns
    -------
    str
    """
    lines = []
    for k, v in meta.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)
