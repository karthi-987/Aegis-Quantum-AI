"""
Run Metadata Collector Module for Aegis Quantum AI (Task 5.6).

Collects system, hardware, framework version, git provenance, and environment telemetry.
"""

from datetime import datetime, timezone
import os
import platform
import socket
import subprocess
import sys
from typing import Dict, Any, Optional
import torch


class RunMetadataCollector:
    """
    Experiment Run Metadata Collector.

    Queries platform, git commit, host environment, and framework versions.
    """

    @classmethod
    def collect_metadata(cls, run_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Collects comprehensive environment and platform run metadata.

        Parameters
        ----------
        run_name : Optional[str], default=None

        Returns
        -------
        Dict[str, Any]
        """
        now_str = datetime.now(timezone.utc).isoformat()
        git_info = cls._get_git_info()

        # PennyLane version
        try:
            import pennylane as qml
            pennylane_ver = qml.__version__
        except ImportError:
            pennylane_ver = "N/A"

        meta = {
            "run_name": run_name or f"run_{now_str}",
            "timestamp": now_str,
            "hostname": socket.gethostname(),
            "os_platform": platform.platform(),
            "architecture": platform.architecture()[0],
            "python_version": sys.version.split()[0],
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
            "pennylane_version": pennylane_ver,
            "git_commit": git_info.get("commit", "N/A"),
            "git_branch": git_info.get("branch", "N/A"),
        }

        if torch.cuda.is_available():
            meta["device_name"] = torch.cuda.get_device_name(0)
            meta["vram_total_mb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 2)
        else:
            meta["device_name"] = "CPU"
            meta["vram_total_mb"] = 0.0

        return meta

    @staticmethod
    def _get_git_info() -> Dict[str, str]:
        """Helper querying git repository commit hash and branch name."""
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
            branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
            return {"commit": commit, "branch": branch}
        except Exception:
            return {"commit": "uncommitted / no-git", "branch": "main"}
