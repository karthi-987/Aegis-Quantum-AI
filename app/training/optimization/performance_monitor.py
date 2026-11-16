"""
Performance Monitor Module for Aegis Quantum AI (Task 4.5).

Tracks GPU/CPU utilization, RAM/VRAM memory footprints, throughput, and step execution timing.
"""

import time
from typing import Dict, Any, Optional
import torch

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class PerformanceMonitor:
    """
    Hardware Performance & Throughput Monitor.

    Measures epoch elapsed time, throughput (samples/sec), CPU RAM, and CUDA VRAM.
    """

    def __init__(self) -> None:
        self.start_time: Optional[float] = None

    def start_epoch(self) -> None:
        """Starts timing for new epoch."""
        self.start_time = time.time()

    def end_epoch(self, num_samples: int = 0) -> Dict[str, Any]:
        """
        Calculates performance statistics for finished epoch.

        Parameters
        ----------
        num_samples : int, default=0
            Total samples processed in epoch.

        Returns
        -------
        Dict[str, Any]
            Performance metrics dictionary.
        """
        elapsed_sec = time.time() - (self.start_time or time.time())
        throughput = round(float(num_samples / elapsed_sec), 2) if (elapsed_sec > 0 and num_samples > 0) else 0.0

        # CPU RAM
        cpu_ram_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 2) if HAS_PSUTIL else 0.0
        cpu_percent = psutil.cpu_percent(interval=None) if HAS_PSUTIL else 0.0

        # GPU VRAM
        gpu_mem_mb = 0.0
        gpu_allocated_mb = 0.0
        if torch.cuda.is_available():
            gpu_allocated_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            gpu_mem_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

        return {
            "epoch_duration_sec": round(elapsed_sec, 2),
            "throughput_samples_per_sec": throughput,
            "cpu_ram_mb": cpu_ram_mb,
            "cpu_utilization_percent": cpu_percent,
            "gpu_allocated_mb": gpu_allocated_mb,
            "peak_gpu_vram_mb": gpu_mem_mb,
        }
