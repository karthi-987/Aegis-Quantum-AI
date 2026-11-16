"""
Metadata Collector Module for Aegis Quantum AI (Task 6.7 - Module 4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Automatically inspects and collects environment hardware specs, software framework versions,
operating system details, and Git version control status.
"""

import sys
import os
import platform
import socket
import getpass
import subprocess
from typing import Dict, Any, Optional

import torch
import numpy as np

from app.research.research_utils import get_iso_timestamp, get_timezone_str


class MetadataCollector:
    """
    Automated Hardware, Environment, and Git Metadata Collector.
    """

    @classmethod
    def get_git_info(cls) -> Dict[str, str]:
        """Collects Git repository metadata (Commit Hash, Branch, Remote)."""
        git_info = {
            "git_commit": "unknown",
            "git_branch": "unknown",
            "git_remote": "unknown",
            "is_dirty": False,
        }

        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
            branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
            remote = subprocess.check_output(["git", "config", "--get", "remote.origin.url"], stderr=subprocess.DEVNULL).decode().strip()
            status = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().strip()

            git_info["git_commit"] = commit
            git_info["git_branch"] = branch
            git_info["git_remote"] = remote or "local"
            git_info["is_dirty"] = len(status) > 0
        except Exception:
            pass

        return git_info

    @classmethod
    def get_pennylane_version(cls) -> str:
        """Retrieves PennyLane version if installed."""
        try:
            import pennylane as qml
            return getattr(qml, "__version__", "installed")
        except ImportError:
            return "not_installed"

    @classmethod
    def collect_metadata(cls, experiment_name: str = "Aegis_Experiment") -> Dict[str, Any]:
        """
        Collects comprehensive environment, system, software, and Git metadata dictionary.
        """
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "N/A"
        gpu_count = torch.cuda.device_count() if cuda_avail else 0

        git_meta = cls.get_git_info()

        metadata = {
            "experiment_name": experiment_name,
            "timestamp": get_iso_timestamp(),
            "timezone": get_timezone_str(),
            "username": getpass.getuser(),
            "hostname": socket.gethostname(),
            "operating_system": platform.platform(),
            "system_processor": platform.processor() or platform.machine(),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "cuda_available": cuda_avail,
            "cuda_version": torch.version.cuda if cuda_avail else "N/A",
            "gpu_name": gpu_name,
            "gpu_count": gpu_count,
            "pennylane_version": cls.get_pennylane_version(),
            "git": git_meta,
        }

        return metadata
