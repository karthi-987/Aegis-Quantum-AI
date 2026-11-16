"""
Compatibility Checker for Aegis Quantum AI v1.0.

Audits runtime platform environment for Python version, PyTorch CUDA/CPU capability,
PySide6 UI availability, PennyLane quantum simulator readiness, and library versions.
"""

import sys
import platform
from dataclasses import dataclass, field
from typing import Dict, Any, List


@dataclass
class CompatibilityReport:
    """Compatibility audit results container."""
    is_compatible: bool = True
    python_ok: bool = True
    pytorch_ok: bool = True
    cuda_available: bool = False
    pennylane_ok: bool = True
    pyside6_ok: bool = True
    numpy_ok: bool = True
    scikit_learn_ok: bool = True
    matplotlib_ok: bool = True
    platform_name: str = ""
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts CompatibilityReport to dictionary."""
        return {
            "is_compatible": self.is_compatible,
            "python_ok": self.python_ok,
            "pytorch_ok": self.pytorch_ok,
            "cuda_available": self.cuda_available,
            "pennylane_ok": self.pennylane_ok,
            "pyside6_ok": self.pyside6_ok,
            "numpy_ok": self.numpy_ok,
            "scikit_learn_ok": self.scikit_learn_ok,
            "matplotlib_ok": self.matplotlib_ok,
            "platform_name": self.platform_name,
            "warnings": self.warnings,
            "errors": self.errors,
        }


class CompatibilityChecker:
    """Performs pre-flight runtime environment compatibility checks."""

    @staticmethod
    def audit_compatibility() -> CompatibilityReport:
        """Audits current environment against system requirements."""
        report = CompatibilityReport()
        report.platform_name = platform.system()

        # Python version check (3.10+)
        py_ver = sys.version_info
        if py_ver.major < 3 or (py_ver.major == 3 and py_ver.minor < 10):
            report.python_ok = False
            report.is_compatible = False
            report.errors.append(f"Python >= 3.10 required. Detected {py_ver.major}.{py_ver.minor}")

        # PyTorch check
        try:
            import torch
            report.pytorch_ok = True
            report.cuda_available = torch.cuda.is_available()
        except ImportError:
            report.pytorch_ok = False
            report.is_compatible = False
            report.errors.append("PyTorch is not installed or importable.")

        # PennyLane check
        try:
            import pennylane
            report.pennylane_ok = True
        except ImportError:
            report.pennylane_ok = False
            report.is_compatible = False
            report.errors.append("PennyLane quantum framework is not installed.")

        # PySide6 check
        try:
            import PySide6
            report.pyside6_ok = True
        except ImportError:
            report.pyside6_ok = False
            report.warnings.append("PySide6 is not installed. Desktop GUI will run in headless mode.")

        # NumPy check
        try:
            import numpy
            report.numpy_ok = True
        except ImportError:
            report.numpy_ok = False
            report.is_compatible = False
            report.errors.append("NumPy is missing.")

        # scikit-learn check
        try:
            import sklearn
            report.scikit_learn_ok = True
        except ImportError:
            report.scikit_learn_ok = False
            report.is_compatible = False
            report.errors.append("scikit-learn is missing.")

        # Matplotlib check
        try:
            import matplotlib
            report.matplotlib_ok = True
        except ImportError:
            report.matplotlib_ok = False
            report.warnings.append("Matplotlib is missing.")

        return report
