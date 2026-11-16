"""
Model Comparator Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Multi-Variant Architecture Comparison:
IEEE benchmark papers require quantitative comparisons across model variants
to justify design choices.  This comparator:

  1. Instantiates each preset (``small``, ``base``, ``large``, ``research``)
     and any custom configurations provided by the researcher.
  2. Runs latency, memory, and throughput profiling for each variant.
  3. Assembles a ``ComparisonTable`` containing all metrics side-by-side.
  4. Computes a ranking score that weights:
       - Latency (lower is better)
       - Throughput (higher is better)
       - Memory (lower is better)
       - Parameter count (lower is better for NISQ)
  5. Returns the ranked table ready for publication.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig
from app.ai.model.model_factory import AegisModelFactory
from app.benchmark.benchmark_runner import BenchmarkRunner
from app.benchmark.memory_profiler import MemoryProfiler
from app.benchmark.throughput_profiler import ThroughputProfiler
from app.benchmark.benchmark_utils import format_benchmark_table
from app.core.logging import logger


@dataclass
class ComparisonTable:
    """
    Side-by-side comparison of multiple AegisQuantumAI model variants.

    Attributes
    ----------
    rows : List[Dict[str, Any]]
        One row per model variant with all benchmark columns.
    ranked : List[Dict[str, Any]]
        Rows sorted by composite ranking score (ascending; lower = better).
    """

    rows: List[Dict[str, Any]] = field(default_factory=list)
    ranked: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts comparison table to a JSON-serialisable dictionary."""
        return {
            "rows": self.rows,
            "ranked": self.ranked,
        }

    def to_markdown(self) -> str:
        """Returns an ASCII/Markdown formatted comparison table string."""
        if not self.ranked:
            return "(no comparison data)"
        cols = [
            "rank", "variant", "total_params", "forward_mean_ms",
            "samples_per_sec", "param_mem_mb", "quantum_ratio",
        ]
        return format_benchmark_table(self.ranked, columns=cols, title="MODEL COMPARISON")


class ModelComparator:
    """
    Multi-Variant AegisQuantumAI Benchmark Comparator.

    Compares Small, Base, Large, Research presets and optional custom
    configurations.  Produces a ranked ``ComparisonTable``.

    Parameters
    ----------
    device : str, default='cpu'
        Target device for all profiling.
    warmup_iterations : int, default=2
        Warmup iterations per variant.
    timed_iterations : int, default=5
        Timed iterations per variant.
    batch_size : int, default=8
        Batch size for all profiling passes.
    input_dim : int, default=40
        Input feature dimension.

    Examples
    --------
    >>> comparator = ModelComparator(timed_iterations=5)
    >>> table = comparator.compare(presets=["small", "base"])
    >>> print(table.to_markdown())
    """

    def __init__(
        self,
        device: str = "cpu",
        warmup_iterations: int = 2,
        timed_iterations: int = 5,
        batch_size: int = 8,
        input_dim: int = 40,
    ) -> None:
        self.device = device
        self.warmup_iterations = warmup_iterations
        self.timed_iterations = timed_iterations
        self.batch_size = batch_size
        self.input_dim = input_dim

    def _profile_variant(
        self,
        variant_name: str,
        model: AegisQuantumAI,
        x: torch.Tensor,
    ) -> Dict[str, Any]:
        """
        Profiles a single model variant and returns a result row dict.

        Parameters
        ----------
        variant_name : str
        model : AegisQuantumAI
        x : torch.Tensor

        Returns
        -------
        Dict[str, Any]
        """
        cfg = model.config

        # ── Latency ──────────────────────────────────────────────────────────
        runner = BenchmarkRunner(
            warmup_iterations=self.warmup_iterations,
            timed_iterations=self.timed_iterations,
            device=self.device,
        )
        model.eval()
        x_dev = x.to(self.device)

        def _fwd() -> None:
            with torch.no_grad():
                model(x_dev)

        fwd_result = runner.run(variant_name, _fwd)

        # ── Memory ───────────────────────────────────────────────────────────
        mem_profiler = MemoryProfiler(model=model, device=self.device)
        mem_result = mem_profiler.profile(x)

        # ── Throughput ───────────────────────────────────────────────────────
        tput_profiler = ThroughputProfiler(
            model=model,
            device=self.device,
            warmup_iterations=self.warmup_iterations,
            timed_iterations=self.timed_iterations,
        )
        tput_result = tput_profiler.profile(x)

        # ── Quantum ratio ─────────────────────────────────────────────────────
        q_params = model.quantum_parameter_count()
        total_params = model.parameter_count()
        q_ratio = q_params / max(total_params, 1)

        return {
            "variant": variant_name,
            "total_params": total_params,
            "classical_params": model.classical_parameter_count(),
            "quantum_params": q_params,
            "quantum_ratio": round(q_ratio, 6),
            "num_qubits": cfg.num_qubits,
            "quantum_layers": cfg.quantum_layers,
            "transformer_layers": cfg.transformer_layers,
            "embedding_dim": cfg.embedding_dim,
            "forward_mean_ms": round(fwd_result.mean_ms, 4),
            "forward_std_ms": round(fwd_result.std_ms, 4),
            "samples_per_sec": round(tput_result.samples_per_sec, 2),
            "param_mem_mb": round(mem_result.parameter_memory_mb, 4),
            "checkpoint_mb": round(mem_result.checkpoint_memory_mb, 4),
        }

    def _compute_ranking_score(self, row: Dict[str, Any]) -> float:
        """
        Computes a composite normalised ranking score.

        Lower score = better.  Score is the equally-weighted sum of:
          - Normalised forward latency (ms)
          - Normalised parameter count
          - Normalised parameter memory (MB)
          - Negative normalised throughput (samples/sec)

        Note: normalisation is relative across all rows; this method
        returns the raw values for later min-max normalisation in
        ``_rank_table``.
        """
        # Returns raw tuple for later normalisation
        return (
            row["forward_mean_ms"],
            row["total_params"],
            row["param_mem_mb"],
            -row["samples_per_sec"],  # negative: higher throughput → better
        )

    def _rank_table(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Min-max normalise metrics and compute composite score."""
        if not rows:
            return []

        def _col_values(key: str) -> List[float]:
            return [float(r[key]) for r in rows]

        def _minmax(vals: List[float]) -> List[float]:
            mn, mx = min(vals), max(vals)
            rng = mx - mn
            if rng < 1e-12:
                return [0.0] * len(vals)
            return [(v - mn) / rng for v in vals]

        lat_norm = _minmax(_col_values("forward_mean_ms"))
        par_norm = _minmax(_col_values("total_params"))
        mem_norm = _minmax(_col_values("param_mem_mb"))
        tput_norm = _minmax([-r["samples_per_sec"] for r in rows])

        scored = []
        for i, row in enumerate(rows):
            score = (lat_norm[i] + par_norm[i] + mem_norm[i] + tput_norm[i]) / 4.0
            scored.append({**row, "composite_score": round(score, 6)})

        scored.sort(key=lambda r: r["composite_score"])
        for rank_idx, row in enumerate(scored, start=1):
            row["rank"] = rank_idx
        return scored

    def compare(
        self,
        presets: Optional[List[str]] = None,
        custom_configs: Optional[Dict[str, AegisModelConfig]] = None,
    ) -> ComparisonTable:
        """
        Run benchmarks across all specified model variants and build a comparison table.

        Parameters
        ----------
        presets : Optional[List[str]], default=['small', 'base', 'large', 'research']
            List of preset names from ``AegisModelFactory``.
        custom_configs : Optional[Dict[str, AegisModelConfig]], default=None
            Named custom configurations to also benchmark.

        Returns
        -------
        ComparisonTable
            Populated and ranked comparison table.
        """
        if presets is None:
            presets = AegisModelFactory.list_presets()

        rows: List[Dict[str, Any]] = []

        for preset_name in presets:
            logger.info(f"[ModelComparator] Profiling preset='{preset_name}'…")
            try:
                cfg = AegisModelFactory.create_config(preset=preset_name, input_dim=self.input_dim)
                model = AegisQuantumAI(config=cfg)
                x = torch.randn(self.batch_size, self.input_dim)
                row = self._profile_variant(preset_name, model, x)
                rows.append(row)
            except Exception as exc:
                logger.warning(f"[ModelComparator] Skipping '{preset_name}': {exc}")

        if custom_configs:
            for name, cfg in custom_configs.items():
                logger.info(f"[ModelComparator] Profiling custom='{name}'…")
                try:
                    model = AegisQuantumAI(config=cfg)
                    x = torch.randn(self.batch_size, cfg.input_dim)
                    row = self._profile_variant(name, model, x)
                    rows.append(row)
                except Exception as exc:
                    logger.warning(f"[ModelComparator] Skipping custom '{name}': {exc}")

        ranked = self._rank_table(rows)

        table = ComparisonTable(rows=rows, ranked=ranked)
        logger.info(
            f"[ModelComparator] Compared {len(rows)} variants. "
            f"Best: '{ranked[0]['variant']}' (score={ranked[0]['composite_score']:.4f})"
            if ranked else "[ModelComparator] No variants compared."
        )
        return table
