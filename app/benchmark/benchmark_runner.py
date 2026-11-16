"""
Benchmark Runner Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Reproducible Performance Evaluation:
The BenchmarkRunner is the central orchestrator for all profiling operations.
It applies a standard IEEE-compliant benchmarking protocol:

  1. Warmup Iterations — Ensure JIT compilation and device caches are primed
     before timing begins, eliminating cold-start bias from results.
  2. Timed Iterations — Precisely timed forward passes using
     ``time.perf_counter`` for nanosecond resolution on CPU and
     ``torch.cuda.synchronize()`` barriers on GPU.
  3. Statistical Aggregation — Computes mean, median, variance, standard
     deviation, min, max, and 95 % confidence intervals over all runs to
     produce statistically robust benchmark reports.

Architecture
------------
BenchmarkResult   : Frozen dataclass holding per-run timing samples and
                    derived statistics.
BenchmarkRunner   : Stateless callable that executes any callable benchmark
                    target and returns a BenchmarkResult.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch

from app.benchmark.benchmark_utils import compute_statistics, confidence_interval_95
from app.core.logging import logger


@dataclass
class BenchmarkResult:
    """
    Container for a single benchmarking run's raw samples and statistics.

    Attributes
    ----------
    name : str
        Human-readable benchmark name.
    warmup_iterations : int
        Number of warmup iterations executed before timing.
    timed_iterations : int
        Number of timed iterations measured.
    samples_ms : List[float]
        Individual iteration durations in milliseconds.
    mean_ms : float
        Arithmetic mean over ``samples_ms``.
    median_ms : float
        Median over ``samples_ms``.
    std_ms : float
        Sample standard deviation over ``samples_ms``.
    variance_ms : float
        Sample variance over ``samples_ms``.
    min_ms : float
        Minimum single-iteration duration.
    max_ms : float
        Maximum single-iteration duration.
    ci95_lower_ms : float
        Lower bound of the 95 % confidence interval.
    ci95_upper_ms : float
        Upper bound of the 95 % confidence interval.
    extra : Dict[str, Any]
        Arbitrary auxiliary benchmark metadata.
    """

    name: str
    warmup_iterations: int
    timed_iterations: int
    samples_ms: List[float] = field(default_factory=list)
    mean_ms: float = 0.0
    median_ms: float = 0.0
    std_ms: float = 0.0
    variance_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    ci95_lower_ms: float = 0.0
    ci95_upper_ms: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to a JSON-serialisable dictionary."""
        return {
            "name": self.name,
            "warmup_iterations": self.warmup_iterations,
            "timed_iterations": self.timed_iterations,
            "mean_ms": round(self.mean_ms, 4),
            "median_ms": round(self.median_ms, 4),
            "std_ms": round(self.std_ms, 4),
            "variance_ms": round(self.variance_ms, 4),
            "min_ms": round(self.min_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "ci95_lower_ms": round(self.ci95_lower_ms, 4),
            "ci95_upper_ms": round(self.ci95_upper_ms, 4),
            "samples_ms": [round(s, 4) for s in self.samples_ms],
            **self.extra,
        }


class BenchmarkRunner:
    """
    IEEE-grade Benchmark Execution Engine.

    Executes any callable target with configurable warmup and timed
    iterations, records per-iteration wall-clock durations, and computes
    robust summary statistics.

    Parameters
    ----------
    warmup_iterations : int, default=3
        Number of warmup iterations executed *before* timing begins.
        Warmup eliminates cold-start JIT / cuDNN caching artefacts.
    timed_iterations : int, default=10
        Number of iterations that contribute to timing statistics.
    device : str, default='cpu'
        Target device identifier ('cpu' or 'cuda').  When set to 'cuda'
        ``torch.cuda.synchronize()`` barriers are inserted around each
        timed iteration.

    Examples
    --------
    >>> runner = BenchmarkRunner(warmup_iterations=2, timed_iterations=5)
    >>> result = runner.run("my_test", lambda: model(x))
    >>> print(result.mean_ms)
    """

    def __init__(
        self,
        warmup_iterations: int = 3,
        timed_iterations: int = 10,
        device: str = "cpu",
    ) -> None:
        if warmup_iterations < 0:
            raise ValueError(
                f"warmup_iterations must be >= 0, got {warmup_iterations}."
            )
        if timed_iterations < 1:
            raise ValueError(
                f"timed_iterations must be >= 1, got {timed_iterations}."
            )

        self.warmup_iterations = warmup_iterations
        self.timed_iterations = timed_iterations
        self.device = device
        self._use_cuda = device == "cuda" and torch.cuda.is_available()

    def run(
        self,
        name: str,
        fn: Callable[[], Any],
        extra: Optional[Dict[str, Any]] = None,
    ) -> BenchmarkResult:
        """
        Execute ``fn`` with warmup then timed iterations.

        Parameters
        ----------
        name : str
            Label stored in the returned ``BenchmarkResult``.
        fn : Callable[[], Any]
            Zero-argument callable to benchmark.  Return value is ignored.
        extra : Optional[Dict[str, Any]], default=None
            Additional metadata to embed in the result.

        Returns
        -------
        BenchmarkResult
            Populated result object with all statistical fields set.
        """
        # ── Warmup ──────────────────────────────────────────────────────────
        for _ in range(self.warmup_iterations):
            fn()

        if self._use_cuda:
            torch.cuda.synchronize()

        # ── Timed Iterations ─────────────────────────────────────────────────
        samples_ms: List[float] = []
        for _ in range(self.timed_iterations):
            if self._use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if self._use_cuda:
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1_000
            samples_ms.append(elapsed_ms)

        # ── Statistics ───────────────────────────────────────────────────────
        stats = compute_statistics(samples_ms)
        ci_lo, ci_hi = confidence_interval_95(samples_ms)

        result = BenchmarkResult(
            name=name,
            warmup_iterations=self.warmup_iterations,
            timed_iterations=self.timed_iterations,
            samples_ms=samples_ms,
            mean_ms=stats["mean"],
            median_ms=stats["median"],
            std_ms=stats["std"],
            variance_ms=stats["variance"],
            min_ms=stats["min"],
            max_ms=stats["max"],
            ci95_lower_ms=ci_lo,
            ci95_upper_ms=ci_hi,
            extra=extra or {},
        )

        logger.debug(
            f"[BenchmarkRunner] '{name}' | mean={result.mean_ms:.2f} ms "
            f"| std={result.std_ms:.2f} ms | n={self.timed_iterations}"
        )
        return result

    def run_multiple(
        self,
        benchmarks: Dict[str, Callable[[], Any]],
    ) -> Dict[str, BenchmarkResult]:
        """
        Execute multiple named benchmarks and return a results mapping.

        Parameters
        ----------
        benchmarks : Dict[str, Callable[[], Any]]
            Mapping from benchmark name to callable.

        Returns
        -------
        Dict[str, BenchmarkResult]
            Name → result mapping.
        """
        results: Dict[str, BenchmarkResult] = {}
        for name, fn in benchmarks.items():
            results[name] = self.run(name, fn)
        return results
