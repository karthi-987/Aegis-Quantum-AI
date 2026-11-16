"""
Throughput Profiler Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Throughput is the primary operational metric for IDS deployment because
Security Operations Centres (SOCs) process millions of network flows per
second.  This profiler measures:

  - Samples/sec — number of individual data-points processed per second.
  - Batches/sec — number of mini-batches processed per second.
  - Predictions/sec — same as samples/sec but includes the argmax decoding
    step to reflect real-world end-to-end prediction throughput.
  - Epoch throughput — estimated throughput when processing a synthetic
    dataset of a given size across multiple epochs.

All measurements respect CUDA synchronisation barriers for accurate GPU
throughput and use the ``BenchmarkRunner`` for statistical aggregation.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from app.benchmark.benchmark_runner import BenchmarkRunner, BenchmarkResult
from app.core.logging import logger


@dataclass
class ThroughputResult:
    """
    Container for throughput profiling outcomes.

    Attributes
    ----------
    batch_size : int
        Batch size used during profiling.
    samples_per_sec : float
        Mean samples processed per second (batch_size / mean_ms * 1000).
    batches_per_sec : float
        Mean batches processed per second (1000 / mean_ms).
    predictions_per_sec : float
        Mean predictions (with argmax) per second.
    epoch_throughput_estimate : float
        Estimated samples/sec over a full synthetic epoch.
    raw_forward : BenchmarkResult
        Underlying BenchmarkResult for forward pass.
    raw_predict : BenchmarkResult
        Underlying BenchmarkResult for prediction pass.
    extra : Dict[str, Any]
        Auxiliary metadata.
    """

    batch_size: int
    samples_per_sec: float
    batches_per_sec: float
    predictions_per_sec: float
    epoch_throughput_estimate: float
    raw_forward: BenchmarkResult
    raw_predict: BenchmarkResult
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to a JSON-serialisable dictionary."""
        return {
            "batch_size": self.batch_size,
            "samples_per_sec": round(self.samples_per_sec, 2),
            "batches_per_sec": round(self.batches_per_sec, 2),
            "predictions_per_sec": round(self.predictions_per_sec, 2),
            "epoch_throughput_estimate": round(self.epoch_throughput_estimate, 2),
            "forward_mean_ms": round(self.raw_forward.mean_ms, 4),
            "predict_mean_ms": round(self.raw_predict.mean_ms, 4),
            **self.extra,
        }


class ThroughputProfiler:
    """
    Samples-per-Second, Batches-per-Second, and Epoch Throughput Profiler.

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
    >>> profiler = ThroughputProfiler(model, device="cpu")
    >>> result = profiler.profile(input_tensor)
    >>> print(result.samples_per_sec)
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
        dataset_size: int = 10_000,
        num_epochs: int = 10,
    ) -> ThroughputResult:
        """
        Measure forward-pass and prediction throughput.

        Parameters
        ----------
        x : torch.Tensor
            Input batch tensor of shape (B, input_dim).
        dataset_size : int, default=10_000
            Synthetic dataset size for epoch throughput estimation.
        num_epochs : int, default=10
            Number of epochs for epoch throughput estimation.

        Returns
        -------
        ThroughputResult
            Populated throughput result container.
        """
        batch_size = x.shape[0]
        x_dev = x.to(self.device)
        self.model.eval()

        # ── Forward pass throughput ──────────────────────────────────────────
        def _forward() -> None:
            with torch.no_grad():
                self.model(x_dev)

        forward_result = self.runner.run("forward_throughput", _forward)

        # ── Prediction throughput (includes argmax) ──────────────────────────
        def _predict() -> None:
            self.model.predict(x_dev)

        predict_result = self.runner.run("predict_throughput", _predict)

        # ── Compute throughput metrics ────────────────────────────────────────
        fwd_mean_ms = max(forward_result.mean_ms, 1e-9)
        pred_mean_ms = max(predict_result.mean_ms, 1e-9)

        samples_per_sec = (batch_size / fwd_mean_ms) * 1_000
        batches_per_sec = 1_000 / fwd_mean_ms
        predictions_per_sec = (batch_size / pred_mean_ms) * 1_000

        # Epoch throughput: estimate total time for all epochs × dataset
        batches_per_epoch = max(1, dataset_size // batch_size)
        total_batches = batches_per_epoch * num_epochs
        total_time_ms = total_batches * fwd_mean_ms
        epoch_throughput = (dataset_size * num_epochs) / (total_time_ms / 1_000)

        logger.info(
            f"[ThroughputProfiler] samples/sec={samples_per_sec:.1f} "
            f"| batches/sec={batches_per_sec:.1f} "
            f"| predictions/sec={predictions_per_sec:.1f}"
        )

        return ThroughputResult(
            batch_size=batch_size,
            samples_per_sec=samples_per_sec,
            batches_per_sec=batches_per_sec,
            predictions_per_sec=predictions_per_sec,
            epoch_throughput_estimate=epoch_throughput,
            raw_forward=forward_result,
            raw_predict=predict_result,
        )

    def profile_batch_sizes(
        self,
        input_dim: int,
        batch_sizes: Optional[list] = None,
    ) -> Dict[int, ThroughputResult]:
        """
        Profile throughput across multiple batch sizes.

        Parameters
        ----------
        input_dim : int
            Feature dimension of random synthetic input.
        batch_sizes : Optional[list], default=[1, 8, 16, 32, 64]
            List of batch sizes to profile.

        Returns
        -------
        Dict[int, ThroughputResult]
            Mapping from batch size → ThroughputResult.
        """
        if batch_sizes is None:
            batch_sizes = [1, 8, 16, 32, 64]

        results: Dict[int, ThroughputResult] = {}
        for bs in batch_sizes:
            x = torch.randn(bs, input_dim)
            results[bs] = self.profile(x)
        return results
