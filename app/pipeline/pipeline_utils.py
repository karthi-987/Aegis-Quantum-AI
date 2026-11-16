"""
Pipeline Utilities Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Cross-Cutting Pipeline Concerns:
This module provides utilities shared by every other pipeline module:

  - ``validate_pipeline_config``     — Structural config validation.
  - ``validate_stage_dependencies``  — Topological sort / cycle detection.
  - ``format_pipeline_summary``      — ASCII execution summary table.
  - ``compute_stage_timing``         — Aggregates per-stage wall-clock timing.
  - ``ensure_pipeline_dir``          — Idempotent directory creation.
  - ``safe_json_serialize``          — Recursive JSON-safe type coercion.
  - ``progress_bar_str``             — Simple text progress bar for CLI output.
  - ``flatten_dict``                 — Flattens nested config dicts for logging.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def ensure_pipeline_dir(path: str) -> str:
    """
    Create ``path`` (and any parents) if it does not already exist.

    Parameters
    ----------
    path : str

    Returns
    -------
    str
        Absolute path string.
    """
    abs_path = os.path.abspath(path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------

def validate_pipeline_config(config: Dict[str, Any]) -> bool:
    """
    Validate top-level pipeline configuration dictionary.

    Checks for required top-level keys and basic type constraints.

    Parameters
    ----------
    config : Dict[str, Any]

    Returns
    -------
    bool
        ``True`` if configuration is structurally valid.

    Raises
    ------
    ValueError
        If a required key is missing or has an invalid type.
    """
    required_keys = {"pipeline_name", "output_dir", "stages"}
    missing = required_keys - set(config.keys())
    if missing:
        raise ValueError(f"Pipeline config missing required keys: {missing}")

    if not isinstance(config["pipeline_name"], str) or not config["pipeline_name"].strip():
        raise ValueError("pipeline_name must be a non-empty string.")

    if not isinstance(config["stages"], list):
        raise ValueError("'stages' must be a list of stage name strings.")

    return True


# ---------------------------------------------------------------------------
# Stage dependency validation (topological sort)
# ---------------------------------------------------------------------------

def validate_stage_dependencies(
    stages: List[str],
    dependencies: Dict[str, List[str]],
) -> List[str]:
    """
    Validate stage dependency graph and return a topologically-sorted execution order.

    Detects cycles using Kahn's algorithm.

    Parameters
    ----------
    stages : List[str]
        All registered stage names.
    dependencies : Dict[str, List[str]]
        Mapping from stage → list of stages that must complete before it.

    Returns
    -------
    List[str]
        Topologically sorted stage execution order.

    Raises
    ------
    ValueError
        If a dependency cycle is detected or an unknown stage is referenced.
    """
    # Validate all dependency references are known stages
    stage_set: Set[str] = set(stages)
    for stage, deps in dependencies.items():
        unknown = set(deps) - stage_set
        if unknown:
            raise ValueError(
                f"Stage '{stage}' depends on unknown stages: {unknown}"
            )

    # Kahn's topological sort
    in_degree: Dict[str, int] = {s: 0 for s in stages}
    adjacency: Dict[str, List[str]] = {s: [] for s in stages}

    for stage, deps in dependencies.items():
        for dep in deps:
            adjacency[dep].append(stage)
            in_degree[stage] += 1

    queue: List[str] = [s for s in stages if in_degree[s] == 0]
    sorted_order: List[str] = []

    while queue:
        node = queue.pop(0)
        sorted_order.append(node)
        for neighbour in adjacency[node]:
            in_degree[neighbour] -= 1
            if in_degree[neighbour] == 0:
                queue.append(neighbour)

    if len(sorted_order) != len(stages):
        remaining = set(stages) - set(sorted_order)
        raise ValueError(
            f"Stage dependency cycle detected involving: {remaining}"
        )

    return sorted_order


# ---------------------------------------------------------------------------
# Timing utilities
# ---------------------------------------------------------------------------

def compute_stage_timing(
    stage_results: Dict[str, Any],
) -> Dict[str, float]:
    """
    Aggregate per-stage elapsed time from stage results.

    Parameters
    ----------
    stage_results : Dict[str, Any]
        Mapping from stage name → result dict (must contain ``'elapsed_sec'``).

    Returns
    -------
    Dict[str, float]
        Mapping from stage name → elapsed seconds.
    """
    return {
        name: float(result.get("elapsed_sec", 0.0))
        for name, result in stage_results.items()
        if isinstance(result, dict)
    }


# ---------------------------------------------------------------------------
# Summary formatting
# ---------------------------------------------------------------------------

def format_pipeline_summary(
    pipeline_name: str,
    stage_results: Dict[str, Any],
    total_elapsed_sec: float,
) -> str:
    """
    Generate an ASCII pipeline execution summary table.

    Parameters
    ----------
    pipeline_name : str
    stage_results : Dict[str, Any]
        Mapping from stage name → result dict with keys ``'status'``,
        ``'elapsed_sec'``, and optionally ``'message'``.
    total_elapsed_sec : float

    Returns
    -------
    str
        Formatted ASCII summary string.
    """
    lines = [
        "=" * 66,
        f"  AEGIS QUANTUM AI — PIPELINE SUMMARY: {pipeline_name}",
        "=" * 66,
        f"  {'Stage':<28} {'Status':<12} {'Time (s)':>8}",
        "  " + "-" * 62,
    ]
    for stage, result in stage_results.items():
        if isinstance(result, dict):
            status = result.get("status", "UNKNOWN")
            elapsed = result.get("elapsed_sec", 0.0)
        else:
            status = "SKIPPED"
            elapsed = 0.0
        lines.append(f"  {stage:<28} {status:<12} {elapsed:>8.2f}")

    lines.append("  " + "-" * 62)
    lines.append(f"  {'TOTAL':<28} {'':12} {total_elapsed_sec:>8.2f}")
    lines.append("=" * 66)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def safe_json_serialize(obj: Any) -> Any:
    """
    Recursively convert objects to JSON-serialisable types.

    Handles NumPy scalars/arrays, PyTorch tensors, Path objects, and
    arbitrary nested structures.

    Parameters
    ----------
    obj : Any

    Returns
    -------
    Any
        JSON-serialisable equivalent.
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
    elif hasattr(obj, "to_dict"):
        return safe_json_serialize(obj.to_dict())
    elif hasattr(obj, "__dict__"):
        return safe_json_serialize(obj.__dict__)
    return obj


# ---------------------------------------------------------------------------
# Progress display
# ---------------------------------------------------------------------------

def progress_bar_str(
    current: int,
    total: int,
    width: int = 30,
    label: str = "",
) -> str:
    """
    Generate a simple text-mode progress bar string.

    Parameters
    ----------
    current : int
        Completed steps.
    total : int
        Total steps.
    width : int, default=30
        Bar character width.
    label : str, default=''
        Optional label appended after the bar.

    Returns
    -------
    str
        Progress bar string, e.g. ``[=========>          ] 45% my_stage``
    """
    fraction = min(current / max(total, 1), 1.0)
    filled = int(fraction * width)
    bar = "=" * filled + (">" if filled < width else "") + " " * (width - filled)
    pct = int(fraction * 100)
    return f"[{bar}] {pct:3d}% {label}"


# ---------------------------------------------------------------------------
# Dict utilities
# ---------------------------------------------------------------------------

def flatten_dict(
    d: Dict[str, Any],
    prefix: str = "",
    sep: str = ".",
) -> Dict[str, Any]:
    """
    Flatten a nested dictionary into a single-level dict with dot-separated keys.

    Parameters
    ----------
    d : Dict[str, Any]
    prefix : str, default=''
    sep : str, default='.'

    Returns
    -------
    Dict[str, Any]
    """
    flat: Dict[str, Any] = {}
    for k, v in d.items():
        full_key = f"{prefix}{sep}{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(flatten_dict(v, prefix=full_key, sep=sep))
        else:
            flat[full_key] = v
    return flat
