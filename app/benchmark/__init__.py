"""
Aegis Quantum AI — Performance Benchmarking & Profiling Framework (Task 5.7).

Public API surface for the benchmark package.

Modules
-------
benchmark_runner      : Orchestrates warmup, timed iterations, and statistics.
latency_profiler      : Measures per-stage and end-to-end forward/backward latency.
memory_profiler       : Measures CPU/GPU peak and activation memory.
throughput_profiler   : Computes samples/sec, batches/sec, predictions/sec.
scalability_profiler  : Benchmarks model across batch sizes, qubit counts, etc.
quantum_profiler      : Measures quantum circuit execution cost and parameters.
model_comparator      : Compares preset architectures and produces ranking tables.
report_generator      : Exports JSON/CSV/Markdown/HTML benchmark reports.
benchmark_utils       : Statistical helpers, confidence intervals, formatting.
"""

from app.benchmark.benchmark_runner import BenchmarkRunner, BenchmarkResult
from app.benchmark.latency_profiler import LatencyProfiler, LatencyResult
from app.benchmark.memory_profiler import MemoryProfiler, MemoryResult
from app.benchmark.throughput_profiler import ThroughputProfiler, ThroughputResult
from app.benchmark.scalability_profiler import ScalabilityProfiler, ScalabilityResult
from app.benchmark.quantum_profiler import QuantumProfiler, QuantumProfileResult
from app.benchmark.model_comparator import ModelComparator, ComparisonTable
from app.benchmark.report_generator import ReportGenerator
from app.benchmark.benchmark_utils import (
    compute_statistics,
    confidence_interval_95,
    format_benchmark_table,
    safe_mean,
    safe_std,
)

__all__ = [
    # Runner
    "BenchmarkRunner",
    "BenchmarkResult",
    # Profilers
    "LatencyProfiler",
    "LatencyResult",
    "MemoryProfiler",
    "MemoryResult",
    "ThroughputProfiler",
    "ThroughputResult",
    "ScalabilityProfiler",
    "ScalabilityResult",
    "QuantumProfiler",
    "QuantumProfileResult",
    # Comparator & Reporter
    "ModelComparator",
    "ComparisonTable",
    "ReportGenerator",
    # Utilities
    "compute_statistics",
    "confidence_interval_95",
    "format_benchmark_table",
    "safe_mean",
    "safe_std",
]
