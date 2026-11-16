"""
Dependency Manifest Generator for Aegis Quantum AI v1.0.

Generates production requirements.txt, environment.yml, dependency_manifest.json,
and version reports.
"""

import os
import sys
import json
import importlib.metadata
from typing import Dict, Any, List, Optional
from app.release.release_utils import ReleaseUtils


class DependencyManifest:
    """Audits installed packages and generates production dependency manifests."""

    CORE_PACKAGES = [
        "torch",
        "pennylane",
        "numpy",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "shap",
        "lime",
        "pyside6",
        "psutil",
        "pytest",
        "pyyaml",
    ]

    def __init__(self, project_root: Optional[str] = None):
        self.project_root = project_root or os.getcwd()

    def audit_installed_dependencies(self) -> Dict[str, str]:
        """Audits installed package versions in environment."""
        installed = {}
        for pkg in self.CORE_PACKAGES:
            try:
                ver = importlib.metadata.version(pkg)
                installed[pkg] = ver
            except Exception:
                installed[pkg] = "not installed"
        return installed

    def generate_requirements_txt(self, output_path: str) -> str:
        """Generates requirements.txt file."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        deps = self.audit_installed_dependencies()
        lines = ["# Aegis Quantum AI v1.0 Production Requirements\n"]
        for pkg, ver in deps.items():
            if ver != "not installed":
                lines.append(f"{pkg}>={ver}\n")
            else:
                lines.append(f"{pkg}\n")
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        return output_path

    def generate_environment_yml(self, output_path: str) -> str:
        """Generates environment.yml for conda/mamba setup."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        deps = self.audit_installed_dependencies()
        lines = [
            "name: aegis-quantum-ai\n",
            "channels:\n",
            "  - pytorch\n",
            "  - conda-forge\n",
            "  - defaults\n",
            "dependencies:\n",
            "  - python>=3.12\n",
            "  - pip\n",
            "  - pip:\n",
        ]
        for pkg, ver in deps.items():
            if ver != "not installed":
                lines.append(f"    - {pkg}=={ver}\n")
            else:
                lines.append(f"    - {pkg}\n")
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        return output_path

    def generate_dependency_manifest_json(self, output_path: str) -> str:
        """Generates structured dependency_manifest.json."""
        deps = self.audit_installed_dependencies()
        manifest = {
            "project_name": "Aegis Quantum AI",
            "version": "1.0.0",
            "python_version": sys.version.split()[0],
            "dependencies": deps,
            "core_frameworks": {
                "quantum_engine": "PennyLane",
                "deep_learning": "PyTorch",
                "ui_engine": "PySide6",
                "explainability": ["SHAP", "LIME"],
            },
        }
        return ReleaseUtils.save_json_manifest(manifest, output_path)

    def generate_version_report_json(self, output_path: str) -> str:
        """Generates version_report.json detailing system build info."""
        sys_info = ReleaseUtils.get_system_environment_info()
        report = {
            "application": "Aegis Quantum AI",
            "version": "1.0.0",
            "build_number": 100,
            "system_info": sys_info,
            "installed_dependencies": self.audit_installed_dependencies(),
        }
        return ReleaseUtils.save_json_manifest(report, output_path)
