"""
System Monitor Module for Aegis Quantum AI (Task 5.2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Hardware Provenance & Resource Profiling:
Tracks CPU, GPU, RAM, VRAM, disk usage, PyTorch CUDA device specs, and execution times
to ensure reproducible experimental telemetry for IEEE publication benchmarks.
"""

import json
import os
import shutil
import time
from typing import Dict, Any
import torch

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

from app.experiment.experiment_utils import collect_system_versions, safe_json_serialize


class SystemMonitor:
    """
    Hardware & System Resource Monitor.

    Queries CPU %, RAM RSS, CUDA VRAM, disk usage, and hardware device specs.
    """

    def __init__(self) -> None:
        self.start_time = time.time()

    @staticmethod
    def get_hardware_snapshot() -> Dict[str, Any]:
        """
        Calculates instantaneous hardware usage snapshot.

        Returns
        -------
        Dict[str, Any]
        """
        snapshot = collect_system_versions()

        # CPU & RAM
        if HAS_PSUTIL:
            proc = psutil.Process()
            snapshot["cpu_usage_percent"] = psutil.cpu_percent(interval=None)
            snapshot["ram_rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 2)
            snapshot["ram_total_gb"] = round(psutil.virtual_memory().total / (1024 * 1024 * 1024), 2)
            snapshot["ram_percent"] = psutil.virtual_memory().percent
        else:
            snapshot["cpu_usage_percent"] = 0.0
            snapshot["ram_rss_mb"] = 0.0

        # Disk
        total, used, free = shutil.disk_usage(os.getcwd())
        snapshot["disk_total_gb"] = round(total / (1024**3), 2)
        snapshot["disk_used_gb"] = round(used / (1024**3), 2)
        snapshot["disk_free_gb"] = round(free / (1024**3), 2)

        # GPU VRAM
        if torch.cuda.is_available():
            snapshot["device_name"] = torch.cuda.get_device_name(0)
            snapshot["gpu_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            snapshot["gpu_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
            snapshot["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        else:
            snapshot["device_name"] = "CPU"
            snapshot["gpu_allocated_mb"] = 0.0
            snapshot["gpu_reserved_mb"] = 0.0

        return snapshot

    def save_hardware_report(self, output_path: str) -> str:
        """
        Saves hardware snapshot report to JSON file.

        Parameters
        ----------
        output_path : str

        Returns
        -------
        str
            Saved file path.
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        snapshot = self.get_hardware_snapshot()
        snapshot["uptime_sec"] = round(time.time() - self.start_time, 2)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(snapshot), f, indent=4)

        return output_path
