"""
Metadata Collector Module for Aegis Quantum AI (Task 6.3 - Module 5).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Hardware & Software Environment Metadata Collection:
Collects Python runtime version, PyTorch / PennyLane versions, CUDA environment, CPU/GPU/RAM hardware details,
OS platform specifications, Git commit hashes, and installed package versions for complete research auditability.
"""

import os
import platform
import sys
import subprocess
from typing import Dict, Any, Optional
import torch

from app.experiments.experiment_utils import get_utc_timestamp, safe_json_serialize
from app.core.logging import logger


class MetadataCollector:
    """
    Collects complete hardware, software runtime, and Git commit environment metadata.
    """

    @staticmethod
    def get_git_info() -> Dict[str, str]:
        """
        Retrieves Git commit hash and current branch if in a git repository.
        """
        git_info = {"commit": "unknown", "branch": "unknown", "is_clean": True}
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode("utf-8").strip()
            branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL).decode("utf-8").strip()
            status = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode("utf-8").strip()
            git_info["commit"] = commit
            git_info["branch"] = branch
            git_info["is_clean"] = (len(status) == 0)
        except Exception:
            pass
        return git_info

    @staticmethod
    def get_hardware_info() -> Dict[str, Any]:
        """
        Retrieves CPU, GPU, and RAM system details.
        """
        hw_info: Dict[str, Any] = {
            "processor": platform.processor() or platform.machine(),
            "python_compiler": platform.python_compiler(),
            "cpu_count": os.cpu_count() or 1,
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "gpu_names": [],
        }

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                hw_info["gpu_names"].append(torch.cuda.get_device_name(i))

        # RAM memory fallback via psutil if available
        try:
            import psutil  # type: ignore
            mem = psutil.virtual_memory()
            hw_info["ram_total_gb"] = round(mem.total / (1024 ** 3), 2)
            hw_info["ram_available_gb"] = round(mem.available / (1024 ** 3), 2)
        except Exception:
            hw_info["ram_total_gb"] = "unknown"

        return hw_info

    @staticmethod
    def get_package_versions() -> Dict[str, str]:
        """
        Collects core AI/ML package version strings.
        """
        packages = ["torch", "pennylane", "numpy", "scipy", "sklearn", "matplotlib", "pandas"]
        versions: Dict[str, str] = {}

        for pkg in packages:
            try:
                mod = __import__(pkg)
                versions[pkg] = getattr(mod, "__version__", "installed")
            except ImportError:
                versions[pkg] = "not installed"

        return versions

    @classmethod
    def collect_metadata(cls, extra_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Compiles complete environment metadata dictionary.
        """
        metadata = {
            "timestamp_utc": get_utc_timestamp(),
            "python_version": sys.version,
            "os_platform": platform.platform(),
            "system_os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.architecture()[0],
            "git": cls.get_git_info(),
            "hardware": cls.get_hardware_info(),
            "packages": cls.get_package_versions(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "pytorch_version": torch.__version__,
        }

        if extra_info:
            metadata["extra"] = safe_json_serialize(extra_info)

        return safe_json_serialize(metadata)
