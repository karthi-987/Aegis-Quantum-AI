"""
Research Utilities Module for Aegis Quantum AI (Task 6.7 - Module 10).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Core utilities supporting experiment lifecycle management, deterministic reproducibility,
file hashing, safe I/O, directory validation, and artifact archival.
"""

import os
import re
import json
import yaml
import shutil
import hashlib
import zipfile
import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np

from app.core.logging import logger


def generate_experiment_id(prefix: str = "EXP", index: int = 1, padding: int = 4) -> str:
    """Generates standardized experiment ID (e.g. 'EXP_0001')."""
    return f"{prefix}_{index:0{padding}d}"


def get_timestamp_str() -> str:
    """Returns formatted timestamp string 'YYYYMMDD_HHMMSS'."""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def get_iso_timestamp() -> str:
    """Returns ISO-8601 formatted timestamp string."""
    return datetime.datetime.now().astimezone().isoformat()


def get_timezone_str() -> str:
    """Returns local timezone string representation."""
    return str(datetime.datetime.now().astimezone().tzinfo)


def format_number(val: Union[int, float, np.number], precision: int = 4, scientific: bool = False) -> str:
    """Formats numerical value for research summaries."""
    if isinstance(val, (int, np.integer)):
        return str(val)
    elif isinstance(val, (float, np.floating)):
        if scientific or (abs(val) > 0 and (abs(val) < 1e-3 or abs(val) >= 1e5)):
            return f"{val:.{precision}e}"
        return f"{val:.{precision}f}"
    return str(val)


def hash_file(filepath: str, algorithm: str = "sha256") -> str:
    """Computes cryptographic hash of a file."""
    hasher = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def hash_directory(directory_path: str, algorithm: str = "sha256") -> str:
    """Computes deterministic cryptographic hash of an entire directory."""
    hasher = hashlib.new(algorithm)
    dir_path = Path(directory_path)

    if not dir_path.exists():
        return ""

    for file_path in sorted(dir_path.rglob("*")):
        if file_path.is_file():
            rel_path = file_path.relative_to(dir_path).as_posix()
            hasher.update(rel_path.encode("utf-8"))
            hasher.update(hash_file(str(file_path), algorithm=algorithm).encode("utf-8"))

    return hasher.hexdigest()


def ensure_dir(path: str) -> str:
    """Ensures directory exists and returns absolute path."""
    abs_path = os.path.abspath(path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


def get_dir_size_bytes(directory_path: str) -> int:
    """Calculates total size of directory in bytes."""
    total = 0
    dir_path = Path(directory_path)
    if dir_path.exists():
        for f in dir_path.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    return total


def get_disk_usage_mb(directory_path: str) -> float:
    """Calculates directory size in Megabytes (MB)."""
    return round(get_dir_size_bytes(directory_path) / (1024.0 * 1024.0), 4)


def safe_read_json(filepath: str, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Safely reads JSON file with fallback default."""
    if not os.path.exists(filepath):
        return default if default is not None else {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"[safe_read_json] Failed reading '{filepath}': {e}")
        return default if default is not None else {}


def safe_write_json(data: Any, filepath: str, indent: int = 4) -> str:
    """Safely writes serializable data to JSON file."""
    ensure_dir(os.path.dirname(filepath))
    temp_path = f"{filepath}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
    os.replace(temp_path, filepath)
    return filepath


def safe_read_yaml(filepath: str, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Safely reads YAML file with fallback default."""
    if not os.path.exists(filepath):
        return default if default is not None else {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.error(f"[safe_read_yaml] Failed reading '{filepath}': {e}")
        return default if default is not None else {}


def safe_write_yaml(data: Any, filepath: str) -> str:
    """Safely writes serializable data to YAML file."""
    ensure_dir(os.path.dirname(filepath))
    temp_path = f"{filepath}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, default_flow_style=False)
    os.replace(temp_path, filepath)
    return filepath


def safe_write_file(content: str, filepath: str) -> str:
    """Safely writes string content to file."""
    ensure_dir(os.path.dirname(filepath))
    temp_path = f"{filepath}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(temp_path, filepath)
    return filepath


def validate_artifact_directory(directory_path: str, required_subdirs: Optional[List[str]] = None) -> Dict[str, Any]:
    """Validates structure and completeness of an experiment artifact directory."""
    subdirs = required_subdirs or [
        "checkpoints", "metrics", "logs", "figures", "tables",
        "predictions", "confusion_matrix", "roc", "calibration",
        "benchmark", "publication", "metadata", "reports"
    ]

    base = Path(directory_path)
    exists = base.exists()
    missing_dirs = []
    found_dirs = []

    if exists:
        for d in subdirs:
            p = base / d
            if p.exists() and p.is_dir():
                found_dirs.append(d)
            else:
                missing_dirs.append(d)

    return {
        "valid": exists and len(missing_dirs) == 0,
        "directory_exists": exists,
        "found_subdirectories": found_dirs,
        "missing_subdirectories": missing_dirs,
        "disk_usage_mb": get_disk_usage_mb(directory_path) if exists else 0.0,
    }


def clean_directory(directory_path: str) -> bool:
    """Removes all contents of a directory while preserving top-level folder."""
    base = Path(directory_path)
    if not base.exists():
        return False
    for item in base.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    return True


def archive_directory_to_zip(directory_path: str, zip_output_path: str) -> str:
    """Archives entire directory into a ZIP package file."""
    ensure_dir(os.path.dirname(zip_output_path))
    shutil.make_archive(zip_output_path.replace(".zip", ""), "zip", directory_path)
    return zip_output_path if zip_output_path.endswith(".zip") else f"{zip_output_path}.zip"
