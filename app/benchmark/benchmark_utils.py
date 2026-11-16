"""
Benchmark Utilities Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Statistical Rigour for IEEE Benchmarks:
All performance numbers reported in IEEE publications must include uncertainty
estimates.  This module provides:

  - ``compute_statistics``        — Mean, median, std, variance, min, max.
  - ``confidence_interval_95``    — Student-t 95 % CI for small sample sizes
                                    (n < 30) using scipy.stats.t when available,
                                    falling back to a conservative 2-σ estimate.
  - ``format_benchmark_table``    — ASCII / Markdown table formatter.
  - ``safe_mean`` / ``safe_std``  — Division-safe wrappers for edge cases.
  - ``aggregate_results``         — Merges multiple BenchmarkResult dicts.
  - ``validate_benchmark_config`` — Validates runner configuration dicts.
  - ``export_to_csv_string``      — Converts a list of result dicts to CSV.
"""

import csv
import io
import math
import statistics
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def safe_mean(values: List[float]) -> float:
    """
    Returns arithmetic mean of ``values``, or 0.0 if empty.

    Parameters
    ----------
    values : List[float]

    Returns
    -------
    float
    """
    return statistics.mean(values) if values else 0.0


def safe_std(values: List[float]) -> float:
    """
    Returns sample standard deviation of ``values``, or 0.0 if fewer than 2 elements.

    Parameters
    ----------
    values : List[float]

    Returns
    -------
    float
    """
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def compute_statistics(values: List[float]) -> Dict[str, float]:
    """
    Compute descriptive statistics over a list of scalar measurements.

    Parameters
    ----------
    values : List[float]
        Raw measurement samples (e.g. latencies in ms).

    Returns
    -------
    Dict[str, float]
        Dictionary with keys: ``mean``, ``median``, ``std``, ``variance``,
        ``min``, ``max``.

    Raises
    ------
    ValueError
        If ``values`` is empty.
    """
    if not values:
        raise ValueError("Cannot compute statistics over an empty list.")

    mean_v = statistics.mean(values)
    median_v = statistics.median(values)
    std_v = statistics.stdev(values) if len(values) >= 2 else 0.0
    var_v = statistics.variance(values) if len(values) >= 2 else 0.0
    min_v = min(values)
    max_v = max(values)

    return {
        "mean": mean_v,
        "median": median_v,
        "std": std_v,
        "variance": var_v,
        "min": min_v,
        "max": max_v,
    }


def confidence_interval_95(
    values: List[float],
) -> Tuple[float, float]:
    """
    Compute the 95 % confidence interval for the mean using Student's t-distribution.

    Falls back to a 2-σ normal approximation when ``scipy`` is unavailable.

    Parameters
    ----------
    values : List[float]
        Raw measurement samples.

    Returns
    -------
    Tuple[float, float]
        ``(lower_bound, upper_bound)`` of the 95 % CI.
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return values[0], values[0]

    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values)
    se = std_v / math.sqrt(n)

    # Attempt scipy for accurate t critical value
    try:
        from scipy import stats as sp_stats  # type: ignore[import]
        t_crit = sp_stats.t.ppf(0.975, df=n - 1)
    except ImportError:
        # Conservative approximation: t ≈ 2.0 for large n; wider for small n
        t_crit = 2.0 if n >= 30 else 2.5

    margin = t_crit * se
    return mean_v - margin, mean_v + margin


# ---------------------------------------------------------------------------
# Table formatting
# ---------------------------------------------------------------------------

def format_benchmark_table(
    results: List[Dict[str, Any]],
    columns: Optional[List[str]] = None,
    title: str = "BENCHMARK RESULTS",
) -> str:
    """
    Format a list of result dictionaries as an ASCII/Markdown-compatible table.

    Parameters
    ----------
    results : List[Dict[str, Any]]
        Each dict is one row.  All dicts should share the same keys.
    columns : Optional[List[str]], default=None
        Column keys to include.  If None, all keys are used.
    title : str, default='BENCHMARK RESULTS'
        Table title displayed above the header row.

    Returns
    -------
    str
        Formatted table string.
    """
    if not results:
        return f"=== {title} ===\n(no data)\n"

    cols = columns if columns else list(results[0].keys())

    # Compute column widths
    widths: Dict[str, int] = {c: max(len(c), 8) for c in cols}
    for row in results:
        for c in cols:
            val = str(row.get(c, ""))
            widths[c] = max(widths[c], len(val))

    def _row_str(row_dict: Dict[str, Any]) -> str:
        parts = []
        for c in cols:
            val = str(row_dict.get(c, ""))
            parts.append(val.ljust(widths[c]))
        return "| " + " | ".join(parts) + " |"

    def _separator() -> str:
        parts = ["-" * widths[c] for c in cols]
        return "|-" + "-|-".join(parts) + "-|"

    header = _row_str({c: c for c in cols})
    lines = [
        f"=== {title} ===",
        header,
        _separator(),
    ]
    for row in results:
        lines.append(_row_str(row))
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Aggregation & validation
# ---------------------------------------------------------------------------

def aggregate_results(
    results: List[Dict[str, Any]],
    key: str = "mean_ms",
) -> Dict[str, float]:
    """
    Aggregate a single numeric field across multiple result dictionaries.

    Parameters
    ----------
    results : List[Dict[str, Any]]
        List of result dictionaries (e.g. from ``BenchmarkResult.to_dict()``).
    key : str, default='mean_ms'
        Numeric field name to aggregate.

    Returns
    -------
    Dict[str, float]
        Aggregate statistics dict (same structure as ``compute_statistics``).
    """
    values = [float(r[key]) for r in results if key in r]
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0,
                "variance": 0.0, "min": 0.0, "max": 0.0}
    return compute_statistics(values)


def validate_benchmark_config(config: Dict[str, Any]) -> bool:
    """
    Validate a benchmark configuration dictionary.

    Required keys: ``warmup_iterations`` (int ≥ 0), ``timed_iterations``
    (int ≥ 1).

    Parameters
    ----------
    config : Dict[str, Any]

    Returns
    -------
    bool
        ``True`` if configuration is valid.

    Raises
    ------
    ValueError
        If any required key is missing or invalid.
    """
    required = {"warmup_iterations", "timed_iterations"}
    missing = required - set(config.keys())
    if missing:
        raise ValueError(f"Missing benchmark config keys: {missing}")

    wi = config["warmup_iterations"]
    ti = config["timed_iterations"]

    if not isinstance(wi, int) or wi < 0:
        raise ValueError(f"warmup_iterations must be int >= 0, got {wi}.")
    if not isinstance(ti, int) or ti < 1:
        raise ValueError(f"timed_iterations must be int >= 1, got {ti}.")

    return True


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def export_to_csv_string(rows: List[Dict[str, Any]]) -> str:
    """
    Convert a list of result dictionaries to a CSV-formatted string.

    Parameters
    ----------
    rows : List[Dict[str, Any]]

    Returns
    -------
    str
        CSV string with header row.
    """
    if not rows:
        return ""

    buffer = io.StringIO()
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        # Flatten list fields to string
        flat = {}
        for k, v in row.items():
            flat[k] = str(v) if isinstance(v, (list, dict)) else v
        writer.writerow(flat)

    return buffer.getvalue()
