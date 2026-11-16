"""
Scalability Profiler Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Scalability Analysis for Publication:
IEEE publications on hybrid quantum-classical models must demonstrate how
the model scales along its primary design axes.  This profiler systematically
benchmarks the AegisQuantumAI model across:

  1. Batch size — showing how forward-pass latency and throughput scale
     with data parallelism.
  2. Input dimension — benchmarking how the FeatureEmbedding layer scales
     with wider input feature spaces.
  3. Qubit count — profiling how VQC execution time scales with num_qubits.
  4. Transformer depth — profiling how latency scales with num_layers.
  5. Fusion dimension — profiling the ResidualHybridFusion dimensionality.

Each sweep creates fresh model instances using ``AegisModelFactory`` presets
or custom configs, executes a forward pass, and records timing statistics.
Results form the raw data for publication-quality scalability plots.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig
from app.benchmark.benchmark_runner import BenchmarkRunner
from app.core.logging import logger


@dataclass
class ScalabilityResult:
    """
    Container for one axis of a scalability sweep.

    Attributes
    ----------
    sweep_axis : str
        Name of the design axis swept (e.g. ``'batch_size'``).
    sweep_values : List[Any]
        Values tried along the sweep axis.
    mean_ms : List[float]
        Mean forward-pass latency per sweep value.
    std_ms : List[float]
        Standard deviation per sweep value.
    samples_per_sec : List[float]
        Samples/sec per sweep value (batch_size / mean_ms * 1000).
    extra : Dict[str, Any]
        Auxiliary metadata (model variant, qubit counts, etc.).
    """

    sweep_axis: str
    sweep_values: List[Any] = field(default_factory=list)
    mean_ms: List[float] = field(default_factory=list)
    std_ms: List[float] = field(default_factory=list)
    samples_per_sec: List[float] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to a JSON-serialisable dictionary."""
        return {
            "sweep_axis": self.sweep_axis,
            "sweep_values": self.sweep_values,
            "mean_ms": [round(v, 4) for v in self.mean_ms],
            "std_ms": [round(v, 4) for v in self.std_ms],
            "samples_per_sec": [round(v, 2) for v in self.samples_per_sec],
            **self.extra,
        }


class ScalabilityProfiler:
    """
    Scalability Benchmarking Suite for AegisQuantumAI Design Axes.

    Parameters
    ----------
    warmup_iterations : int, default=2
        Warmup iterations per configuration.
    timed_iterations : int, default=5
        Timed iterations per configuration.
    device : str, default='cpu'
        Target device.

    Examples
    --------
    >>> profiler = ScalabilityProfiler(timed_iterations=5)
    >>> result = profiler.sweep_batch_size(base_config, [1, 8, 32])
    >>> print(result.mean_ms)
    """

    def __init__(
        self,
        warmup_iterations: int = 2,
        timed_iterations: int = 5,
        device: str = "cpu",
    ) -> None:
        self.warmup_iterations = warmup_iterations
        self.timed_iterations = timed_iterations
        self.device = device

    def _make_runner(self) -> BenchmarkRunner:
        return BenchmarkRunner(
            warmup_iterations=self.warmup_iterations,
            timed_iterations=self.timed_iterations,
            device=self.device,
        )

    def _time_model(
        self,
        model: AegisQuantumAI,
        x: torch.Tensor,
        label: str,
    ) -> tuple:
        """Runs a timed forward pass and returns (mean_ms, std_ms, samples_per_sec)."""
        model.eval()
        x_dev = x.to(self.device)
        runner = self._make_runner()

        def _fn() -> None:
            with torch.no_grad():
                model(x_dev)

        result = runner.run(label, _fn)
        mean_ms = max(result.mean_ms, 1e-9)
        samples_per_sec = (x.shape[0] / mean_ms) * 1_000
        return result.mean_ms, result.std_ms, samples_per_sec

    # ── Public sweep methods ─────────────────────────────────────────────────

    def sweep_batch_size(
        self,
        base_config: AegisModelConfig,
        batch_sizes: Optional[List[int]] = None,
    ) -> ScalabilityResult:
        """
        Sweep forward-pass latency across different batch sizes.

        Parameters
        ----------
        base_config : AegisModelConfig
            Base model configuration (fixed architecture).
        batch_sizes : Optional[List[int]], default=[1, 4, 8, 16, 32]

        Returns
        -------
        ScalabilityResult
        """
        if batch_sizes is None:
            batch_sizes = [1, 4, 8, 16, 32]

        model = AegisQuantumAI(config=base_config)
        result = ScalabilityResult(sweep_axis="batch_size")

        for bs in batch_sizes:
            x = torch.randn(bs, base_config.input_dim)
            mean_ms, std_ms, sps = self._time_model(model, x, f"bs={bs}")
            result.sweep_values.append(bs)
            result.mean_ms.append(mean_ms)
            result.std_ms.append(std_ms)
            result.samples_per_sec.append(sps)
            logger.debug(f"[ScalabilityProfiler] batch_size={bs} → {mean_ms:.2f} ms")

        return result

    def sweep_input_dim(
        self,
        base_config: AegisModelConfig,
        input_dims: Optional[List[int]] = None,
        batch_size: int = 16,
    ) -> ScalabilityResult:
        """
        Sweep across different input feature dimensions.

        Parameters
        ----------
        base_config : AegisModelConfig
        input_dims : Optional[List[int]], default=[10, 20, 40, 80]
        batch_size : int, default=16

        Returns
        -------
        ScalabilityResult
        """
        if input_dims is None:
            input_dims = [10, 20, 40, 80]

        result = ScalabilityResult(sweep_axis="input_dim")

        for idim in input_dims:
            cfg = AegisModelConfig(
                input_dim=idim,
                embedding_dim=base_config.embedding_dim,
                transformer_layers=base_config.transformer_layers,
                transformer_heads=base_config.transformer_heads,
                compression_dim=base_config.compression_dim,
                num_qubits=base_config.num_qubits,
                quantum_layers=base_config.quantum_layers,
                fusion_dim=base_config.fusion_dim,
                attention_heads=base_config.attention_heads,
                classifier_hidden_dim=base_config.classifier_hidden_dim,
                num_classes=base_config.num_classes,
            )
            model = AegisQuantumAI(config=cfg)
            x = torch.randn(batch_size, idim)
            mean_ms, std_ms, sps = self._time_model(model, x, f"idim={idim}")
            result.sweep_values.append(idim)
            result.mean_ms.append(mean_ms)
            result.std_ms.append(std_ms)
            result.samples_per_sec.append(sps)
            logger.debug(f"[ScalabilityProfiler] input_dim={idim} → {mean_ms:.2f} ms")

        return result

    def sweep_qubits(
        self,
        base_config: AegisModelConfig,
        qubit_counts: Optional[List[int]] = None,
        batch_size: int = 8,
    ) -> ScalabilityResult:
        """
        Sweep across different qubit counts (VQC complexity).

        Parameters
        ----------
        base_config : AegisModelConfig
        qubit_counts : Optional[List[int]], default=[2, 4, 6, 8]
        batch_size : int, default=8

        Returns
        -------
        ScalabilityResult
        """
        if qubit_counts is None:
            qubit_counts = [2, 4, 6, 8]

        result = ScalabilityResult(sweep_axis="num_qubits")

        for nq in qubit_counts:
            # compression_dim must be >= num_qubits and < embedding_dim
            compression_dim = max(nq, base_config.compression_dim)
            cfg = AegisModelConfig(
                input_dim=base_config.input_dim,
                embedding_dim=base_config.embedding_dim,
                transformer_layers=base_config.transformer_layers,
                transformer_heads=base_config.transformer_heads,
                compression_dim=compression_dim,
                num_qubits=nq,
                quantum_layers=base_config.quantum_layers,
                fusion_dim=base_config.fusion_dim,
                attention_heads=base_config.attention_heads,
                classifier_hidden_dim=base_config.classifier_hidden_dim,
                num_classes=base_config.num_classes,
            )
            model = AegisQuantumAI(config=cfg)
            x = torch.randn(batch_size, base_config.input_dim)
            mean_ms, std_ms, sps = self._time_model(model, x, f"qubits={nq}")
            result.sweep_values.append(nq)
            result.mean_ms.append(mean_ms)
            result.std_ms.append(std_ms)
            result.samples_per_sec.append(sps)
            logger.debug(f"[ScalabilityProfiler] num_qubits={nq} → {mean_ms:.2f} ms")

        return result

    def sweep_transformer_depth(
        self,
        base_config: AegisModelConfig,
        depths: Optional[List[int]] = None,
        batch_size: int = 8,
    ) -> ScalabilityResult:
        """
        Sweep across different transformer layer depths.

        Parameters
        ----------
        base_config : AegisModelConfig
        depths : Optional[List[int]], default=[1, 2, 3, 4]
        batch_size : int, default=8

        Returns
        -------
        ScalabilityResult
        """
        if depths is None:
            depths = [1, 2, 3, 4]

        result = ScalabilityResult(sweep_axis="transformer_layers")

        for depth in depths:
            cfg = AegisModelConfig(
                input_dim=base_config.input_dim,
                embedding_dim=base_config.embedding_dim,
                transformer_layers=depth,
                transformer_heads=base_config.transformer_heads,
                compression_dim=base_config.compression_dim,
                num_qubits=base_config.num_qubits,
                quantum_layers=base_config.quantum_layers,
                fusion_dim=base_config.fusion_dim,
                attention_heads=base_config.attention_heads,
                classifier_hidden_dim=base_config.classifier_hidden_dim,
                num_classes=base_config.num_classes,
            )
            model = AegisQuantumAI(config=cfg)
            x = torch.randn(batch_size, base_config.input_dim)
            mean_ms, std_ms, sps = self._time_model(model, x, f"depth={depth}")
            result.sweep_values.append(depth)
            result.mean_ms.append(mean_ms)
            result.std_ms.append(std_ms)
            result.samples_per_sec.append(sps)
            logger.debug(f"[ScalabilityProfiler] transformer_layers={depth} → {mean_ms:.2f} ms")

        return result

    def sweep_fusion_dim(
        self,
        base_config: AegisModelConfig,
        fusion_dims: Optional[List[int]] = None,
        batch_size: int = 8,
    ) -> ScalabilityResult:
        """
        Sweep across different fusion layer dimensions.

        Parameters
        ----------
        base_config : AegisModelConfig
        fusion_dims : Optional[List[int]], default=[16, 32, 64]
        batch_size : int, default=8

        Returns
        -------
        ScalabilityResult
        """
        if fusion_dims is None:
            fusion_dims = [16, 32, 64]

        result = ScalabilityResult(sweep_axis="fusion_dim")

        for fd in fusion_dims:
            # attention_heads must divide fusion_dim; use 2 as a safe divisor
            a_heads = min(base_config.attention_heads, fd)
            while fd % a_heads != 0 and a_heads > 1:
                a_heads -= 1

            cfg = AegisModelConfig(
                input_dim=base_config.input_dim,
                embedding_dim=base_config.embedding_dim,
                transformer_layers=base_config.transformer_layers,
                transformer_heads=base_config.transformer_heads,
                compression_dim=base_config.compression_dim,
                num_qubits=base_config.num_qubits,
                quantum_layers=base_config.quantum_layers,
                fusion_dim=fd,
                attention_heads=a_heads,
                classifier_hidden_dim=base_config.classifier_hidden_dim,
                num_classes=base_config.num_classes,
            )
            model = AegisQuantumAI(config=cfg)
            x = torch.randn(batch_size, base_config.input_dim)
            mean_ms, std_ms, sps = self._time_model(model, x, f"fd={fd}")
            result.sweep_values.append(fd)
            result.mean_ms.append(mean_ms)
            result.std_ms.append(std_ms)
            result.samples_per_sec.append(sps)
            logger.debug(f"[ScalabilityProfiler] fusion_dim={fd} → {mean_ms:.2f} ms")

        return result
