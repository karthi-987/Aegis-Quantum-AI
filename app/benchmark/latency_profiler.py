"""
Latency Profiler Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
End-to-End and Per-Stage Latency Analysis:
Measuring where time is spent inside a hybrid Quantum-Classical model is
critical for identifying performance bottlenecks and guiding hardware
co-design.  This profiler records:

  - Forward pass latency (no gradient tape).
  - Backward pass latency (gradient computation only).
  - Prediction latency (argmax post-processing included).
  - End-to-end pipeline latency (data → prediction).
  - Per-stage latency by hooking PyTorch ``nn.Module`` forward hooks to
    every named sub-module of the AegisQuantumAI architecture.

All measurements are performed with ``torch.no_grad()`` where gradients are
not needed, and with ``torch.enable_grad()`` for backward profiling, ensuring
no unintended graph retention.  CUDA synchronisation barriers are inserted
automatically when a GPU device is active.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from app.benchmark.benchmark_runner import BenchmarkRunner, BenchmarkResult
from app.core.logging import logger


@dataclass
class LatencyResult:
    """
    Container for all latency profiling outcomes.

    Attributes
    ----------
    forward_ms : BenchmarkResult
        Forward pass timing statistics.
    backward_ms : Optional[BenchmarkResult]
        Backward pass timing statistics (None if skipped).
    prediction_ms : BenchmarkResult
        Predict / argmax timing statistics.
    end_to_end_ms : BenchmarkResult
        Full pipeline (data → prediction) timing statistics.
    per_stage_ms : Dict[str, float]
        Per sub-module mean latency in milliseconds (single forward pass).
    """

    forward_ms: BenchmarkResult
    backward_ms: Optional[BenchmarkResult]
    prediction_ms: BenchmarkResult
    end_to_end_ms: BenchmarkResult
    per_stage_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts all latency results to a JSON-serialisable dictionary."""
        result = {
            "forward_ms": self.forward_ms.to_dict(),
            "prediction_ms": self.prediction_ms.to_dict(),
            "end_to_end_ms": self.end_to_end_ms.to_dict(),
            "per_stage_ms": self.per_stage_ms,
        }
        if self.backward_ms is not None:
            result["backward_ms"] = self.backward_ms.to_dict()
        return result


class LatencyProfiler:
    """
    Per-Stage and End-to-End Latency Profiler for AegisQuantumAI.

    Parameters
    ----------
    model : nn.Module
        Target PyTorch model to profile.
    device : str, default='cpu'
        Torch device string ('cpu' or 'cuda').
    warmup_iterations : int, default=3
        Warmup iterations before timing.
    timed_iterations : int, default=10
        Timed iterations for statistical aggregation.

    Examples
    --------
    >>> profiler = LatencyProfiler(model, device="cpu")
    >>> result = profiler.profile(input_tensor)
    >>> print(result.forward_ms.mean_ms)
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        warmup_iterations: int = 3,
        timed_iterations: int = 10,
    ) -> None:
        self.model = model
        self.device = device
        self.runner = BenchmarkRunner(
            warmup_iterations=warmup_iterations,
            timed_iterations=timed_iterations,
            device=device,
        )

    def profile(
        self,
        x: torch.Tensor,
        profile_backward: bool = False,
    ) -> LatencyResult:
        """
        Execute all latency profiling passes on input tensor ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (B, input_dim).
        profile_backward : bool, default=False
            Whether to measure backward pass latency.  Requires model to be in
            training mode and gradients to be enabled.

        Returns
        -------
        LatencyResult
            Populated latency result container.
        """
        self.model.eval()
        x_dev = x.to(self.device)

        # ── Forward pass latency ─────────────────────────────────────────────
        def _forward() -> None:
            with torch.no_grad():
                self.model(x_dev)

        forward_result = self.runner.run("forward_pass", _forward)

        # ── Backward pass latency ────────────────────────────────────────────
        backward_result: Optional[BenchmarkResult] = None
        if profile_backward:
            self.model.train()

            def _backward() -> None:
                out = self.model(x_dev)
                if isinstance(out, tuple):
                    out = out[0]
                loss = out.sum()
                loss.backward()
                self.model.zero_grad()

            backward_result = self.runner.run("backward_pass", _backward)
            self.model.eval()

        # ── Prediction latency (includes argmax) ─────────────────────────────
        def _predict() -> None:
            self.model.predict(x_dev)

        prediction_result = self.runner.run("prediction", _predict)

        # ── End-to-end pipeline latency ──────────────────────────────────────
        def _end_to_end() -> None:
            x_cpu = x.clone()
            x_in = x_cpu.to(self.device)
            with torch.no_grad():
                logits = self.model(x_in)
                if isinstance(logits, tuple):
                    logits = logits[0]
                _ = torch.argmax(logits, dim=-1).cpu()

        e2e_result = self.runner.run("end_to_end", _end_to_end)

        # ── Per-stage latency via forward hooks ───────────────────────────────
        per_stage = self._profile_stages(x_dev)

        logger.info(
            f"[LatencyProfiler] forward={forward_result.mean_ms:.2f}ms "
            f"| prediction={prediction_result.mean_ms:.2f}ms "
            f"| e2e={e2e_result.mean_ms:.2f}ms"
        )

        return LatencyResult(
            forward_ms=forward_result,
            backward_ms=backward_result,
            prediction_ms=prediction_result,
            end_to_end_ms=e2e_result,
            per_stage_ms=per_stage,
        )

    def _profile_stages(self, x: torch.Tensor) -> Dict[str, float]:
        """
        Measure per sub-module forward latency using PyTorch forward hooks.

        Each named immediate child module of the model is hooked.  A single
        forward pass is executed and the wall-clock time inside each hook is
        recorded.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor (already on correct device).

        Returns
        -------
        Dict[str, float]
            Mapping from module name to mean elapsed time in milliseconds.
        """
        stage_times: Dict[str, List[float]] = {}
        handles = []

        def _make_hook(name: str):
            def _hook(module: nn.Module, inp: Any, out: Any) -> None:
                t = time.perf_counter()
                stage_times.setdefault(name, []).append(
                    (t - _hook._start) * 1_000  # type: ignore[attr-defined]
                )

            _hook._start = time.perf_counter()  # type: ignore[attr-defined]
            return _hook

        for name, module in self.model.named_children():
            hook = _make_hook(name)
            handles.append(module.register_forward_hook(hook))

        # Execute a single forward pass with hooks active
        self.model.eval()
        with torch.no_grad():
            self.model(x)

        for h in handles:
            h.remove()

        # Collect timing — each hook records elapsed since its _start was set
        # so we need to re-profile with proper start injection
        return self._profile_stages_precise(x)

    def _profile_stages_precise(self, x: torch.Tensor) -> Dict[str, float]:
        """Precise per-stage profiling using pre/post hooks."""
        stage_times: Dict[str, float] = {}
        _timers: Dict[str, float] = {}
        handles = []

        for name, module in self.model.named_children():
            stage_name = name

            def _pre(mod: nn.Module, inp: Any, _n: str = stage_name) -> None:
                _timers[_n] = time.perf_counter()

            def _post(mod: nn.Module, inp: Any, out: Any, _n: str = stage_name) -> None:
                if _n in _timers:
                    stage_times[_n] = (time.perf_counter() - _timers[_n]) * 1_000

            handles.append(module.register_forward_pre_hook(_pre))
            handles.append(module.register_forward_hook(_post))

        self.model.eval()
        with torch.no_grad():
            self.model(x)

        for h in handles:
            h.remove()

        return stage_times
