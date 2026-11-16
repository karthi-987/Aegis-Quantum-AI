"""
Comprehensive PyTorch Unit & Integration Tests for Task 5.7
— Performance Benchmarking & Profiling Framework.

Test Coverage
-------------
Module                     Tests
-------------------------- ------
benchmark_utils            10
benchmark_runner           8
latency_profiler           7
memory_profiler            6
throughput_profiler        6
scalability_profiler       5
quantum_profiler           6
model_comparator           5
report_generator           6
End-to-end integration     3
                           ---
Total                      62
"""

import json
import os
import time
import tempfile
import math
from typing import Any, Dict, List

import pytest
import torch
import torch.nn as nn

# ── Benchmark package imports ────────────────────────────────────────────────
from app.benchmark import (
    BenchmarkRunner,
    BenchmarkResult,
    LatencyProfiler,
    LatencyResult,
    MemoryProfiler,
    MemoryResult,
    ThroughputProfiler,
    ThroughputResult,
    ScalabilityProfiler,
    ScalabilityResult,
    QuantumProfiler,
    QuantumProfileResult,
    ModelComparator,
    ComparisonTable,
    ReportGenerator,
    compute_statistics,
    confidence_interval_95,
    format_benchmark_table,
    safe_mean,
    safe_std,
)
from app.benchmark.benchmark_utils import (
    aggregate_results,
    validate_benchmark_config,
    export_to_csv_string,
)

# ── Model imports ─────────────────────────────────────────────────────────────
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig
from app.ai.model.model_factory import AegisModelFactory


# ============================================================================
# Shared Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def small_config() -> AegisModelConfig:
    """Minimal AegisQuantumAI config for fast test execution."""
    return AegisModelConfig(
        input_dim=16,
        embedding_dim=32,
        transformer_layers=1,
        transformer_heads=4,
        compression_dim=16,
        num_qubits=4,
        quantum_layers=1,
        fusion_dim=16,
        attention_heads=2,
        classifier_hidden_dim=32,
        num_classes=3,
        dropout=0.0,
    )


@pytest.fixture(scope="module")
def small_model(small_config) -> AegisQuantumAI:
    """Shared small AegisQuantumAI instance (module scope for speed)."""
    return AegisQuantumAI(config=small_config)


@pytest.fixture(scope="module")
def sample_batch(small_config) -> torch.Tensor:
    """Fixed random batch tensor for reproducible profiling."""
    torch.manual_seed(42)
    return torch.randn(4, small_config.input_dim)


@pytest.fixture
def tmp_dir(tmp_path) -> str:
    """Per-test temporary directory."""
    return str(tmp_path)


# ============================================================================
# MODULE: benchmark_utils — 10 tests
# ============================================================================

class TestBenchmarkUtils:
    """Tests for statistical utilities in benchmark_utils."""

    def test_compute_statistics_basic(self):
        """1. compute_statistics returns correct mean, median, std."""
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        stats = compute_statistics(values)
        assert stats["mean"] == pytest.approx(30.0)
        assert stats["median"] == pytest.approx(30.0)
        assert stats["min"] == pytest.approx(10.0)
        assert stats["max"] == pytest.approx(50.0)
        assert stats["std"] > 0
        assert stats["variance"] > 0

    def test_compute_statistics_single_value(self):
        """2. compute_statistics with single element returns zero std/variance."""
        stats = compute_statistics([5.0])
        assert stats["mean"] == pytest.approx(5.0)
        assert stats["std"] == pytest.approx(0.0)
        assert stats["variance"] == pytest.approx(0.0)

    def test_compute_statistics_empty_raises(self):
        """3. compute_statistics raises ValueError on empty list."""
        with pytest.raises(ValueError):
            compute_statistics([])

    def test_confidence_interval_95_basic(self):
        """4. confidence_interval_95 returns valid [lo, hi] with lo <= hi."""
        values = [10.0, 12.0, 11.0, 13.0, 9.0, 10.5, 11.5, 12.5, 10.8, 11.2]
        lo, hi = confidence_interval_95(values)
        assert lo <= hi
        mean_v = sum(values) / len(values)
        assert lo < mean_v < hi

    def test_confidence_interval_95_single(self):
        """5. confidence_interval_95 with one value returns (value, value)."""
        lo, hi = confidence_interval_95([42.0])
        assert lo == pytest.approx(42.0)
        assert hi == pytest.approx(42.0)

    def test_confidence_interval_95_empty(self):
        """6. confidence_interval_95 with empty list returns (0.0, 0.0)."""
        lo, hi = confidence_interval_95([])
        assert lo == pytest.approx(0.0)
        assert hi == pytest.approx(0.0)

    def test_safe_mean_empty(self):
        """7. safe_mean returns 0.0 for empty list."""
        assert safe_mean([]) == pytest.approx(0.0)

    def test_safe_std_single(self):
        """8. safe_std returns 0.0 for single-element list."""
        assert safe_std([99.0]) == pytest.approx(0.0)

    def test_format_benchmark_table_nonempty(self):
        """9. format_benchmark_table returns a non-empty string with column headers."""
        rows = [{"model": "small", "mean_ms": 5.0}, {"model": "base", "mean_ms": 10.0}]
        table = format_benchmark_table(rows, title="TEST TABLE")
        assert "TEST TABLE" in table
        assert "model" in table
        assert "mean_ms" in table

    def test_format_benchmark_table_empty(self):
        """10. format_benchmark_table handles empty list gracefully."""
        table = format_benchmark_table([], title="EMPTY")
        assert "EMPTY" in table
        assert "no data" in table

    def test_validate_benchmark_config_valid(self):
        """10b. validate_benchmark_config passes valid config."""
        cfg = {"warmup_iterations": 3, "timed_iterations": 10}
        assert validate_benchmark_config(cfg) is True

    def test_validate_benchmark_config_invalid_missing(self):
        """10c. validate_benchmark_config raises ValueError on missing key."""
        with pytest.raises(ValueError):
            validate_benchmark_config({"warmup_iterations": 2})

    def test_export_to_csv_string(self):
        """10d. export_to_csv_string returns CSV with header."""
        rows = [{"name": "test", "mean_ms": 5.0}]
        csv_str = export_to_csv_string(rows)
        assert "name" in csv_str
        assert "mean_ms" in csv_str
        assert "test" in csv_str

    def test_aggregate_results(self):
        """10e. aggregate_results computes correct mean over key."""
        results = [{"mean_ms": 10.0}, {"mean_ms": 20.0}, {"mean_ms": 30.0}]
        agg = aggregate_results(results, key="mean_ms")
        assert agg["mean"] == pytest.approx(20.0)
        assert agg["min"] == pytest.approx(10.0)
        assert agg["max"] == pytest.approx(30.0)


# ============================================================================
# MODULE: benchmark_runner — 8 tests
# ============================================================================

class TestBenchmarkRunner:
    """Tests for BenchmarkRunner core execution engine."""

    def test_runner_basic_execution(self):
        """1. BenchmarkRunner runs a callable and returns BenchmarkResult."""
        counter = {"n": 0}

        def fn():
            counter["n"] += 1

        runner = BenchmarkRunner(warmup_iterations=2, timed_iterations=5)
        result = runner.run("test", fn)

        assert isinstance(result, BenchmarkResult)
        assert result.name == "test"
        # warmup(2) + timed(5) = 7 total calls
        assert counter["n"] == 7

    def test_runner_statistics_populated(self):
        """2. BenchmarkResult has all statistical fields populated."""
        runner = BenchmarkRunner(warmup_iterations=1, timed_iterations=5)
        result = runner.run("stats_test", lambda: time.sleep(0.001))

        assert result.mean_ms > 0
        assert result.median_ms > 0
        assert result.min_ms > 0
        assert result.max_ms >= result.min_ms
        assert len(result.samples_ms) == 5

    def test_runner_confidence_interval(self):
        """3. BenchmarkResult ci95 bounds are ordered correctly."""
        runner = BenchmarkRunner(warmup_iterations=1, timed_iterations=10)
        result = runner.run("ci_test", lambda: time.sleep(0.001))
        assert result.ci95_lower_ms <= result.mean_ms <= result.ci95_upper_ms

    def test_runner_to_dict(self):
        """4. BenchmarkResult.to_dict() returns JSON-serialisable dict."""
        runner = BenchmarkRunner(warmup_iterations=1, timed_iterations=3)
        result = runner.run("dict_test", lambda: None)
        d = result.to_dict()
        assert isinstance(d, dict)
        # Verify JSON serialisability
        json_str = json.dumps(d)
        assert len(json_str) > 0

    def test_runner_extra_metadata(self):
        """5. BenchmarkRunner.run stores extra metadata in result."""
        runner = BenchmarkRunner(warmup_iterations=0, timed_iterations=3)
        result = runner.run("extra_test", lambda: None, extra={"key": "value"})
        assert result.extra["key"] == "value"
        assert result.to_dict()["key"] == "value"

    def test_runner_run_multiple(self):
        """6. BenchmarkRunner.run_multiple returns dict with all results."""
        runner = BenchmarkRunner(warmup_iterations=1, timed_iterations=3)
        fns = {"a": lambda: None, "b": lambda: None, "c": lambda: None}
        results = runner.run_multiple(fns)
        assert set(results.keys()) == {"a", "b", "c"}
        assert all(isinstance(r, BenchmarkResult) for r in results.values())

    def test_runner_invalid_warmup_raises(self):
        """7. BenchmarkRunner raises ValueError for negative warmup."""
        with pytest.raises(ValueError):
            BenchmarkRunner(warmup_iterations=-1, timed_iterations=5)

    def test_runner_invalid_timed_raises(self):
        """8. BenchmarkRunner raises ValueError for zero timed iterations."""
        with pytest.raises(ValueError):
            BenchmarkRunner(warmup_iterations=0, timed_iterations=0)


# ============================================================================
# MODULE: latency_profiler — 7 tests
# ============================================================================

class TestLatencyProfiler:
    """Tests for LatencyProfiler per-stage and end-to-end latency."""

    def test_latency_profile_returns_result(self, small_model, sample_batch):
        """1. LatencyProfiler.profile returns LatencyResult."""
        profiler = LatencyProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert isinstance(result, LatencyResult)

    def test_latency_forward_positive(self, small_model, sample_batch):
        """2. Forward pass mean latency is positive."""
        profiler = LatencyProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert result.forward_ms.mean_ms > 0

    def test_latency_prediction_positive(self, small_model, sample_batch):
        """3. Prediction mean latency is positive."""
        profiler = LatencyProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert result.prediction_ms.mean_ms > 0

    def test_latency_end_to_end_positive(self, small_model, sample_batch):
        """4. End-to-end mean latency is positive."""
        profiler = LatencyProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert result.end_to_end_ms.mean_ms > 0

    def test_latency_per_stage_populated(self, small_model, sample_batch):
        """5. Per-stage latency dict is non-empty with valid stage names."""
        profiler = LatencyProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert isinstance(result.per_stage_ms, dict)
        assert len(result.per_stage_ms) > 0
        for v in result.per_stage_ms.values():
            assert v >= 0.0

    def test_latency_to_dict_serialisable(self, small_model, sample_batch):
        """6. LatencyResult.to_dict() is JSON-serialisable."""
        profiler = LatencyProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        d = result.to_dict()
        json_str = json.dumps(d, default=str)
        assert len(json_str) > 0

    def test_latency_backward_none_when_skipped(self, small_model, sample_batch):
        """7. backward_ms is None when profile_backward=False."""
        profiler = LatencyProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch, profile_backward=False)
        assert result.backward_ms is None


# ============================================================================
# MODULE: memory_profiler — 6 tests
# ============================================================================

class TestMemoryProfiler:
    """Tests for MemoryProfiler CPU memory measurements."""

    def test_memory_profile_returns_result(self, small_model, sample_batch):
        """1. MemoryProfiler.profile returns MemoryResult."""
        profiler = MemoryProfiler(small_model, device="cpu")
        result = profiler.profile(sample_batch)
        assert isinstance(result, MemoryResult)

    def test_parameter_memory_positive(self, small_model, sample_batch):
        """2. Parameter memory is positive for non-trivial model."""
        profiler = MemoryProfiler(small_model)
        result = profiler.profile(sample_batch)
        assert result.parameter_memory_mb > 0

    def test_checkpoint_memory_positive(self, small_model, sample_batch):
        """3. Checkpoint memory is positive."""
        profiler = MemoryProfiler(small_model)
        result = profiler.profile(sample_batch)
        assert result.checkpoint_memory_mb > 0

    def test_activation_memory_nonnegative(self, small_model, sample_batch):
        """4. Activation memory estimate is non-negative."""
        profiler = MemoryProfiler(small_model)
        result = profiler.profile(sample_batch)
        assert result.activation_memory_mb >= 0

    def test_memory_to_dict(self, small_model, sample_batch):
        """5. MemoryResult.to_dict() returns JSON-serialisable dict."""
        profiler = MemoryProfiler(small_model)
        result = profiler.profile(sample_batch)
        d = result.to_dict()
        json.dumps(d)  # Should not raise
        assert "parameter_memory_mb" in d

    def test_gpu_zeros_on_cpu(self, small_model, sample_batch):
        """6. GPU memory fields are 0.0 when device=cpu."""
        profiler = MemoryProfiler(small_model, device="cpu")
        result = profiler.profile(sample_batch)
        assert result.gpu_allocated_mb == pytest.approx(0.0)
        assert result.gpu_reserved_mb == pytest.approx(0.0)
        assert result.gpu_peak_mb == pytest.approx(0.0)


# ============================================================================
# MODULE: throughput_profiler — 6 tests
# ============================================================================

class TestThroughputProfiler:
    """Tests for ThroughputProfiler samples/sec and epoch estimates."""

    def test_throughput_profile_returns_result(self, small_model, sample_batch):
        """1. ThroughputProfiler.profile returns ThroughputResult."""
        profiler = ThroughputProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert isinstance(result, ThroughputResult)

    def test_samples_per_sec_positive(self, small_model, sample_batch):
        """2. samples_per_sec is positive."""
        profiler = ThroughputProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert result.samples_per_sec > 0

    def test_batches_per_sec_positive(self, small_model, sample_batch):
        """3. batches_per_sec is positive."""
        profiler = ThroughputProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert result.batches_per_sec > 0

    def test_predictions_per_sec_positive(self, small_model, sample_batch):
        """4. predictions_per_sec is positive."""
        profiler = ThroughputProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        assert result.predictions_per_sec > 0

    def test_epoch_throughput_estimate_positive(self, small_model, sample_batch):
        """5. epoch_throughput_estimate is positive."""
        profiler = ThroughputProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch, dataset_size=100, num_epochs=2)
        assert result.epoch_throughput_estimate > 0

    def test_throughput_to_dict(self, small_model, sample_batch):
        """6. ThroughputResult.to_dict() is JSON-serialisable."""
        profiler = ThroughputProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(sample_batch)
        d = result.to_dict()
        json.dumps(d)  # Should not raise
        assert "samples_per_sec" in d


# ============================================================================
# MODULE: scalability_profiler — 5 tests
# ============================================================================

class TestScalabilityProfiler:
    """Tests for ScalabilityProfiler design-axis sweeps."""

    def test_sweep_batch_size(self, small_config):
        """1. sweep_batch_size returns ScalabilityResult with correct axis."""
        profiler = ScalabilityProfiler(warmup_iterations=1, timed_iterations=2)
        result = profiler.sweep_batch_size(small_config, batch_sizes=[2, 4])
        assert isinstance(result, ScalabilityResult)
        assert result.sweep_axis == "batch_size"
        assert result.sweep_values == [2, 4]
        assert len(result.mean_ms) == 2
        assert all(v > 0 for v in result.mean_ms)

    def test_sweep_input_dim(self, small_config):
        """2. sweep_input_dim produces correct sweep axis label."""
        profiler = ScalabilityProfiler(warmup_iterations=1, timed_iterations=2)
        result = profiler.sweep_input_dim(small_config, input_dims=[8, 16])
        assert result.sweep_axis == "input_dim"
        assert len(result.mean_ms) == 2

    def test_sweep_qubits(self, small_config):
        """3. sweep_qubits produces valid latency for each qubit count."""
        profiler = ScalabilityProfiler(warmup_iterations=1, timed_iterations=2)
        result = profiler.sweep_qubits(small_config, qubit_counts=[2, 4])
        assert result.sweep_axis == "num_qubits"
        assert len(result.mean_ms) == 2
        assert all(v > 0 for v in result.mean_ms)

    def test_sweep_transformer_depth(self, small_config):
        """4. sweep_transformer_depth returns correct number of data points."""
        profiler = ScalabilityProfiler(warmup_iterations=1, timed_iterations=2)
        result = profiler.sweep_transformer_depth(small_config, depths=[1, 2])
        assert result.sweep_axis == "transformer_layers"
        assert len(result.sweep_values) == 2

    def test_scalability_to_dict(self, small_config):
        """5. ScalabilityResult.to_dict() is JSON-serialisable."""
        profiler = ScalabilityProfiler(warmup_iterations=1, timed_iterations=2)
        result = profiler.sweep_batch_size(small_config, batch_sizes=[2])
        d = result.to_dict()
        json.dumps(d)
        assert "sweep_axis" in d
        assert "mean_ms" in d


# ============================================================================
# MODULE: quantum_profiler — 6 tests
# ============================================================================

class TestQuantumProfiler:
    """Tests for QuantumProfiler VQC and QFE isolated measurements."""

    def test_quantum_profile_returns_result(self, small_model):
        """1. QuantumProfiler.profile returns QuantumProfileResult."""
        profiler = QuantumProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(batch_size=2)
        assert isinstance(result, QuantumProfileResult)

    def test_quantum_parameters_positive(self, small_model):
        """2. Quantum parameter count is positive."""
        profiler = QuantumProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(batch_size=2)
        assert result.quantum_parameters > 0

    def test_quantum_ratio_in_range(self, small_model):
        """3. quantum_ratio is in [0, 1]."""
        profiler = QuantumProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(batch_size=2)
        assert 0.0 <= result.quantum_ratio <= 1.0

    def test_circuit_depth_positive(self, small_model):
        """4. Circuit depth is a positive integer."""
        profiler = QuantumProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(batch_size=2)
        assert result.circuit_depth > 0

    def test_vqc_execution_latency_positive(self, small_model):
        """5. VQC execution mean latency is positive."""
        profiler = QuantumProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(batch_size=2)
        assert result.vqc_execution_ms.mean_ms > 0

    def test_quantum_to_dict_serialisable(self, small_model):
        """6. QuantumProfileResult.to_dict() is JSON-serialisable."""
        profiler = QuantumProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        result = profiler.profile(batch_size=2)
        d = result.to_dict()
        json.dumps(d)
        assert "num_qubits" in d
        assert "quantum_ratio" in d


# ============================================================================
# MODULE: model_comparator — 5 tests
# ============================================================================

class TestModelComparator:
    """Tests for ModelComparator multi-variant comparison."""

    def test_compare_two_presets(self):
        """1. ModelComparator compares two presets without error."""
        comparator = ModelComparator(
            warmup_iterations=1,
            timed_iterations=2,
            batch_size=4,
            input_dim=16,
        )
        table = comparator.compare(presets=["small", "base"])
        assert isinstance(table, ComparisonTable)
        assert len(table.rows) == 2

    def test_ranked_table_has_ranks(self):
        """2. Ranked table assigns rank 1 to the best variant."""
        comparator = ModelComparator(
            warmup_iterations=1,
            timed_iterations=2,
            batch_size=4,
            input_dim=16,
        )
        table = comparator.compare(presets=["small", "base"])
        ranks = [r["rank"] for r in table.ranked]
        assert 1 in ranks
        assert 2 in ranks

    def test_comparison_table_to_dict(self):
        """3. ComparisonTable.to_dict() is JSON-serialisable."""
        comparator = ModelComparator(
            warmup_iterations=1,
            timed_iterations=2,
            batch_size=4,
            input_dim=16,
        )
        table = comparator.compare(presets=["small"])
        d = table.to_dict()
        json.dumps(d, default=str)
        assert "rows" in d
        assert "ranked" in d

    def test_comparison_table_markdown(self):
        """4. ComparisonTable.to_markdown() returns non-empty string."""
        comparator = ModelComparator(
            warmup_iterations=1,
            timed_iterations=2,
            batch_size=4,
            input_dim=16,
        )
        table = comparator.compare(presets=["small"])
        md = table.to_markdown()
        assert isinstance(md, str)
        assert len(md) > 0

    def test_compare_custom_config(self, small_config):
        """5. ModelComparator accepts custom AegisModelConfig."""
        comparator = ModelComparator(
            warmup_iterations=1,
            timed_iterations=2,
            batch_size=4,
            input_dim=small_config.input_dim,
        )
        table = comparator.compare(
            presets=[],
            custom_configs={"tiny_custom": small_config},
        )
        assert len(table.rows) == 1
        assert table.rows[0]["variant"] == "tiny_custom"


# ============================================================================
# MODULE: report_generator — 6 tests
# ============================================================================

class TestReportGenerator:
    """Tests for ReportGenerator multi-format output."""

    def test_generate_json(self, tmp_dir):
        """1. ReportGenerator.generate_json() creates a valid JSON file."""
        gen = ReportGenerator(output_dir=tmp_dir, report_name="test_bench")
        gen.add_section("latency", {"mean_ms": 5.0, "std_ms": 0.5})
        path = gen.generate_json()
        assert os.path.exists(path)
        with open(path, "r") as f:
            data = json.load(f)
        assert data["report_name"] == "test_bench"
        assert "sections" in data

    def test_generate_csv(self, tmp_dir):
        """2. ReportGenerator.generate_csv() creates a readable CSV file."""
        gen = ReportGenerator(output_dir=tmp_dir, report_name="test_bench")
        gen.add_section("throughput", {"samples_per_sec": 1000.0})
        path = gen.generate_csv()
        assert os.path.exists(path)
        with open(path, "r") as f:
            content = f.read()
        assert "section" in content

    def test_generate_markdown(self, tmp_dir):
        """3. ReportGenerator.generate_markdown() creates a Markdown file."""
        gen = ReportGenerator(output_dir=tmp_dir, report_name="test_bench")
        gen.add_section("memory", {"param_mb": 2.5})
        path = gen.generate_markdown()
        assert os.path.exists(path)
        with open(path, "r") as f:
            content = f.read()
        assert "# Benchmark Report" in content
        assert "memory" in content.lower() or "Memory" in content

    def test_generate_html(self, tmp_dir):
        """4. ReportGenerator.generate_html() creates a valid HTML file."""
        gen = ReportGenerator(output_dir=tmp_dir, report_name="test_bench")
        gen.add_section("quantum", {"num_qubits": 4, "quantum_ratio": 0.05})
        path = gen.generate_html()
        assert os.path.exists(path)
        with open(path, "r") as f:
            content = f.read()
        assert "<!DOCTYPE html>" in content
        assert "Benchmark Report" in content

    def test_generate_all_returns_all_paths(self, tmp_dir):
        """5. ReportGenerator.generate_all() returns all four format paths."""
        gen = ReportGenerator(output_dir=tmp_dir, report_name="test_bench")
        gen.add_sections({"a": {"x": 1}, "b": {"y": 2}})
        paths = gen.generate_all()
        assert set(paths.keys()) == {"json", "csv", "markdown", "html"}
        for path in paths.values():
            assert os.path.exists(path)

    def test_add_sections_bulk(self, tmp_dir):
        """6. add_sections() bulk-adds multiple sections."""
        gen = ReportGenerator(output_dir=tmp_dir, report_name="test_bench")
        gen.add_sections({"s1": {"a": 1}, "s2": {"b": 2}, "s3": {"c": 3}})
        assert len(gen._sections) == 3
        assert "s1" in gen._sections


# ============================================================================
# End-to-End Integration Tests — 3 tests
# ============================================================================

class TestEndToEndBenchmarking:
    """Full pipeline integration tests for the benchmark framework."""

    def test_full_latency_to_report(self, small_model, sample_batch, tmp_dir):
        """
        E2E-1. Full latency profiling → report generation workflow.

        Pipeline:
          LatencyProfiler → to_dict() → ReportGenerator → generate_all()
        """
        profiler = LatencyProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        lat_result = profiler.profile(sample_batch)

        gen = ReportGenerator(output_dir=tmp_dir, report_name="e2e_latency")
        gen.add_section("latency", lat_result.to_dict())
        paths = gen.generate_all()

        assert all(os.path.exists(p) for p in paths.values())

        # Verify JSON content integrity
        with open(paths["json"], "r") as f:
            data = json.load(f)
        assert "latency" in data["sections"]
        assert "forward_ms" in data["sections"]["latency"]

    def test_full_throughput_memory_report(self, small_model, sample_batch, tmp_dir):
        """
        E2E-2. Throughput + memory profiling combined into a single report.
        """
        tput_profiler = ThroughputProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        tput_result = tput_profiler.profile(sample_batch)

        mem_profiler = MemoryProfiler(small_model)
        mem_result = mem_profiler.profile(sample_batch)

        gen = ReportGenerator(output_dir=tmp_dir, report_name="e2e_combined")
        gen.add_sections({
            "throughput": tput_result.to_dict(),
            "memory": mem_result.to_dict(),
        })
        paths = gen.generate_all()

        assert all(os.path.exists(p) for p in paths.values())

        with open(paths["json"], "r") as f:
            data = json.load(f)
        assert "throughput" in data["sections"]
        assert "memory" in data["sections"]
        assert data["sections"]["throughput"]["samples_per_sec"] > 0

    def test_full_quantum_scalability_report(self, small_model, small_config, tmp_dir):
        """
        E2E-3. Quantum profiling + scalability sweep → complete benchmark report.
        """
        # Quantum profiling
        q_profiler = QuantumProfiler(small_model, warmup_iterations=1, timed_iterations=3)
        q_result = q_profiler.profile(batch_size=2)

        # Scalability sweep
        sc_profiler = ScalabilityProfiler(warmup_iterations=1, timed_iterations=2)
        sc_result = sc_profiler.sweep_batch_size(small_config, batch_sizes=[2, 4])

        gen = ReportGenerator(output_dir=tmp_dir, report_name="e2e_quantum_scale")
        gen.add_sections({
            "quantum": q_result.to_dict(),
            "scalability_batch_size": sc_result.to_dict(),
        })
        paths = gen.generate_all()

        assert all(os.path.exists(p) for p in paths.values())

        with open(paths["json"], "r") as f:
            data = json.load(f)
        assert "quantum" in data["sections"]
        assert data["sections"]["quantum"]["num_qubits"] == small_config.num_qubits
        assert data["sections"]["scalability_batch_size"]["sweep_axis"] == "batch_size"
