"""
Confidence Intervals Module for Aegis Quantum AI (Task 6.5 - Module 5).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Publication-Grade Confidence Interval Estimation:
Computes statistical confidence intervals for evaluation metrics:
- Bootstrap percentile method (non-parametric)
- Student-t distribution method (small sample parametric)
- Normal approximation method (large sample parametric)
Supports 90%, 95%, and 99% confidence levels for IEEE journal tables.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, asdict
import numpy as np
from scipy import stats

from app.evaluation.evaluation_utils import result_serialization, safe_divide


@dataclass
class ConfidenceInterval:
    """Dataclass storing estimated confidence interval bounds and metadata."""

    metric_name: str
    point_estimate: float
    lower_bound: float
    upper_bound: float
    margin_of_error: float
    confidence_level: float  # e.g., 0.95 or 0.99
    method: str  # 'bootstrap', 'student_t', 'normal'

    def to_dict(self) -> Dict[str, Any]:
        """Converts confidence interval to JSON-serializable dictionary."""
        return result_serialization(asdict(self))


class ConfidenceIntervalCalculator:
    """
    Confidence Interval Calculator supporting Bootstrap, Student-t, and Normal Approximation methods.
    """

    @classmethod
    def compute_interval(
        cls,
        sample: Union[List[float], np.ndarray],
        metric_name: str = "metric",
        method: str = "bootstrap",
        confidence_level: float = 0.95,
        n_bootstraps: int = 1000,
        seed: int = 42,
    ) -> ConfidenceInterval:
        """
        Computes confidence interval for given sample array.

        Parameters
        ----------
        sample : Union[List[float], np.ndarray]
        metric_name : str, default='metric'
        method : str, default='bootstrap' ('bootstrap', 'student_t', 'normal')
        confidence_level : float, default=0.95 (0.95, 0.99)
        n_bootstraps : int, default=1000
        seed : int, default=42

        Returns
        -------
        ConfidenceInterval
        """
        arr = np.array(sample, dtype=float)
        if len(arr) == 0:
            return ConfidenceInterval(metric_name, 0.0, 0.0, 0.0, 0.0, confidence_level, method)

        point_est = float(np.mean(arr))
        alpha = 1.0 - confidence_level

        if method == "normal":
            return cls._compute_normal(arr, metric_name, point_est, confidence_level, alpha)
        elif method == "student_t":
            return cls._compute_student_t(arr, metric_name, point_est, confidence_level, alpha)
        else:  # bootstrap (default)
            return cls._compute_bootstrap(arr, metric_name, point_est, confidence_level, alpha, n_bootstraps, seed)

    @classmethod
    def _compute_bootstrap(
        cls,
        arr: np.ndarray,
        metric_name: str,
        point_est: float,
        confidence_level: float,
        alpha: float,
        n_bootstraps: int,
        seed: int,
    ) -> ConfidenceInterval:
        """Bootstrap percentile method for confidence interval estimation."""
        np.random.seed(seed)
        n = len(arr)
        boot_means = []

        for _ in range(n_bootstraps):
            indices = np.random.choice(n, size=n, replace=True)
            boot_means.append(np.mean(arr[indices]))

        lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
        upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
        margin = float((upper - lower) / 2.0)

        return ConfidenceInterval(
            metric_name=metric_name,
            point_estimate=point_est,
            lower_bound=lower,
            upper_bound=upper,
            margin_of_error=margin,
            confidence_level=confidence_level,
            method="bootstrap",
        )

    @classmethod
    def _compute_student_t(
        cls,
        arr: np.ndarray,
        metric_name: str,
        point_est: float,
        confidence_level: float,
        alpha: float,
    ) -> ConfidenceInterval:
        """Student-t distribution method for confidence interval estimation."""
        n = len(arr)
        if n < 2:
            return ConfidenceInterval(metric_name, point_est, point_est, point_est, 0.0, confidence_level, "student_t")

        std_err = float(stats.sem(arr))
        h = float(std_err * stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))

        lower = point_est - h
        upper = point_est + h

        return ConfidenceInterval(
            metric_name=metric_name,
            point_estimate=point_est,
            lower_bound=float(lower),
            upper_bound=float(upper),
            margin_of_error=float(h),
            confidence_level=confidence_level,
            method="student_t",
        )

    @classmethod
    def _compute_normal(
        cls,
        arr: np.ndarray,
        metric_name: str,
        point_est: float,
        confidence_level: float,
        alpha: float,
    ) -> ConfidenceInterval:
        """Normal distribution approximation method."""
        n = len(arr)
        if n < 2:
            return ConfidenceInterval(metric_name, point_est, point_est, point_est, 0.0, confidence_level, "normal")

        std_err = float(np.std(arr, ddof=1) / np.sqrt(n))
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        h = z * std_err

        lower = point_est - h
        upper = point_est + h

        return ConfidenceInterval(
            metric_name=metric_name,
            point_estimate=point_est,
            lower_bound=float(lower),
            upper_bound=float(upper),
            margin_of_error=float(h),
            confidence_level=confidence_level,
            method="normal",
        )
