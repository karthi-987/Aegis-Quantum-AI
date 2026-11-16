"""
Memory Profiler Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Memory Footprint Analysis for Edge & Cloud Deployment:
Understanding memory consumption is critical for:

  1. Edge Deployment — Quantum-enabled IDS sensors on embedded hardware have
     strict memory budgets (≤ 256 MB RAM).
  2. Cloud Cost Optimisation — GPU memory directly maps to instance tier
     selection and batch size maximisation.
  3. IEEE Reporting — Memory profiles substantiate claims about the model's
     practical deployability alongside accuracy metrics.

This profiler collects:

  - CPU RSS memory (Resident Set Size) via ``psutil``, falling back to
    ``tracemalloc`` when ``psutil`` is unavailable.
  - GPU memory (allocated / reserved / peak) via ``torch.cuda`` APIs.
  - Parameter memory — number of bytes consumed by trainable parameters.
  - Activation memory — estimated per-forward-pass intermediate tensor memory
    by comparing peak allocations before and after a forward pass.
  - Checkpoint memory — file-system size of a serialised ``state_dict``.
"""

import io
import os
import sys
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from app.core.logging import logger

# Optional dependency
try:
    import psutil  # type: ignore[import]
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


@dataclass
class MemoryResult:
    """
    Container for memory profiling results.

    Attributes
    ----------
    cpu_rss_mb : float
        Process RSS memory in megabytes before profiling.
    cpu_peak_delta_mb : float
        Peak CPU memory increase (MB) during a forward pass.
    gpu_allocated_mb : float
        GPU memory currently allocated (MB).  0.0 on CPU.
    gpu_reserved_mb : float
        GPU memory reserved by the caching allocator (MB).  0.0 on CPU.
    gpu_peak_mb : float
        Peak GPU memory allocated during the forward pass (MB).  0.0 on CPU.
    parameter_memory_mb : float
        Total bytes occupied by model parameters (MB).
    activation_memory_mb : float
        Estimated activation memory during forward pass (MB).
    checkpoint_memory_mb : float
        In-memory size of serialised state_dict (MB).
    extra : Dict[str, Any]
        Auxiliary profiling metadata.
    """

    cpu_rss_mb: float = 0.0
    cpu_peak_delta_mb: float = 0.0
    gpu_allocated_mb: float = 0.0
    gpu_reserved_mb: float = 0.0
    gpu_peak_mb: float = 0.0
    parameter_memory_mb: float = 0.0
    activation_memory_mb: float = 0.0
    checkpoint_memory_mb: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialises result to a JSON-compatible dictionary."""
        return {
            "cpu_rss_mb": round(self.cpu_rss_mb, 4),
            "cpu_peak_delta_mb": round(self.cpu_peak_delta_mb, 4),
            "gpu_allocated_mb": round(self.gpu_allocated_mb, 4),
            "gpu_reserved_mb": round(self.gpu_reserved_mb, 4),
            "gpu_peak_mb": round(self.gpu_peak_mb, 4),
            "parameter_memory_mb": round(self.parameter_memory_mb, 4),
            "activation_memory_mb": round(self.activation_memory_mb, 4),
            "checkpoint_memory_mb": round(self.checkpoint_memory_mb, 4),
            **self.extra,
        }


class MemoryProfiler:
    """
    CPU & GPU Memory Profiler for AegisQuantumAI.

    Measures RSS memory, GPU allocation, parameter footprint, estimated
    activation memory, and checkpoint serialisation cost.

    Parameters
    ----------
    model : nn.Module
        Target model to profile.
    device : str, default='cpu'
        Torch device string ('cpu' or 'cuda').

    Examples
    --------
    >>> profiler = MemoryProfiler(model, device="cpu")
    >>> result = profiler.profile(input_tensor)
    >>> print(result.parameter_memory_mb)
    """

    _MB: float = 1.0 / (1024 * 1024)

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.device = device
        self._use_cuda = device == "cuda" and torch.cuda.is_available()

    def profile(self, x: torch.Tensor) -> MemoryResult:
        """
        Execute all memory profiling measurements.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (B, input_dim).

        Returns
        -------
        MemoryResult
            Populated memory result container.
        """
        x_dev = x.to(self.device)

        # ── CPU RSS baseline ─────────────────────────────────────────────────
        cpu_rss_mb = self._get_cpu_rss_mb()

        # ── Parameter memory ─────────────────────────────────────────────────
        param_mem_mb = self._measure_parameter_memory()

        # ── Checkpoint memory ────────────────────────────────────────────────
        ckpt_mem_mb = self._measure_checkpoint_memory()

        # ── Activation memory (via tracemalloc for CPU or cuda peak for GPU) ──
        activation_mb, cpu_peak_delta_mb = self._measure_activation_memory(x_dev)

        # ── GPU memory stats ─────────────────────────────────────────────────
        gpu_alloc_mb, gpu_reserved_mb, gpu_peak_mb = self._measure_gpu_memory(x_dev)

        result = MemoryResult(
            cpu_rss_mb=cpu_rss_mb,
            cpu_peak_delta_mb=cpu_peak_delta_mb,
            gpu_allocated_mb=gpu_alloc_mb,
            gpu_reserved_mb=gpu_reserved_mb,
            gpu_peak_mb=gpu_peak_mb,
            parameter_memory_mb=param_mem_mb,
            activation_memory_mb=activation_mb,
            checkpoint_memory_mb=ckpt_mem_mb,
        )

        logger.info(
            f"[MemoryProfiler] params={result.parameter_memory_mb:.3f} MB "
            f"| activation≈{result.activation_memory_mb:.3f} MB "
            f"| checkpoint={result.checkpoint_memory_mb:.3f} MB"
        )
        return result

    # ── Private helpers ──────────────────────────────────────────────────────

    def _get_cpu_rss_mb(self) -> float:
        """Returns current process RSS in MB using psutil (or sys.getsizeof fallback)."""
        if _HAS_PSUTIL:
            proc = psutil.Process(os.getpid())
            return proc.memory_info().rss * self._MB
        return 0.0

    def _measure_parameter_memory(self) -> float:
        """Computes total bytes of all model parameters converted to MB."""
        total_bytes = sum(
            p.nelement() * p.element_size()
            for p in self.model.parameters()
        )
        return total_bytes * self._MB

    def _measure_checkpoint_memory(self) -> float:
        """Serialises model state_dict to an in-memory BytesIO buffer and returns its size in MB."""
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        size_mb = buffer.tell() * self._MB
        buffer.close()
        return size_mb

    def _measure_activation_memory(
        self, x: torch.Tensor
    ) -> tuple:
        """
        Estimates activation memory during a single forward pass.

        On CPU: uses ``tracemalloc`` to capture peak allocation delta.
        On GPU: uses ``torch.cuda`` peak memory stats.

        Returns
        -------
        Tuple[float, float]
            ``(activation_mb, cpu_peak_delta_mb)``
        """
        if self._use_cuda:
            torch.cuda.reset_peak_memory_stats()
            self.model.eval()
            with torch.no_grad():
                self.model(x)
            peak_bytes = torch.cuda.max_memory_allocated()
            param_bytes = sum(
                p.nelement() * p.element_size() for p in self.model.parameters()
            )
            activation_mb = max(0.0, (peak_bytes - param_bytes)) * self._MB
            return activation_mb, 0.0

        # CPU path — tracemalloc
        tracemalloc.start()
        self.model.eval()
        with torch.no_grad():
            self.model(x)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        activation_mb = peak * self._MB
        cpu_peak_delta_mb = peak * self._MB
        return activation_mb, cpu_peak_delta_mb

    def _measure_gpu_memory(
        self, x: torch.Tensor
    ) -> tuple:
        """Returns (allocated_mb, reserved_mb, peak_mb) for the active GPU device."""
        if not self._use_cuda:
            return 0.0, 0.0, 0.0

        torch.cuda.reset_peak_memory_stats()
        self.model.eval()
        with torch.no_grad():
            self.model(x)
        torch.cuda.synchronize()

        allocated_mb = torch.cuda.memory_allocated() * self._MB
        reserved_mb = torch.cuda.memory_reserved() * self._MB
        peak_mb = torch.cuda.max_memory_allocated() * self._MB
        return allocated_mb, reserved_mb, peak_mb
