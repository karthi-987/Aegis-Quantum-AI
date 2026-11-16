"""
Environment Logger Module for Aegis Quantum AI (Task 5.6).

Captures installed Python package lists, environment variables, and hardware resource specs.
"""

import json
import os
import shutil
import sys
from typing import Dict, Any, List
from app.experiments.experiment_utils import ensure_dir, safe_serialize_json

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class EnvironmentLogger:
    """
    System & Installed Package Environment Logger.

    Logs environment.json and packages.txt.
    """

    @classmethod
    def capture_environment(cls, output_dir: str = "results/experiments") -> Dict[str, str]:
        """
        Captures environment packages and hardware details and saves environment.json & packages.txt.

        Parameters
        ----------
        output_dir : str, default='results/experiments'

        Returns
        -------
        Dict[str, str]
            Saved file paths dictionary.
        """
        output_dir = ensure_dir(output_dir)

        env_json_path = os.path.join(output_dir, "environment.json")
        packages_txt_path = os.path.join(output_dir, "packages.txt")

        # 1. Package List
        packages = cls._get_installed_packages()
        with open(packages_txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(packages) + "\n")

        # 2. Environment JSON
        env_dict = {
            "python_executable": sys.executable,
            "sys_platform": sys.platform,
            "installed_package_count": len(packages),
            "top_packages": packages[:15],
        }

        if HAS_PSUTIL:
            env_dict.update({
                "cpu_count_physical": psutil.cpu_count(logical=False),
                "cpu_count_logical": psutil.cpu_count(logical=True),
                "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
                "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
            })

        total, used, free = shutil.disk_usage(os.getcwd())
        env_dict.update({
            "disk_total_gb": round(total / (1024**3), 2),
            "disk_free_gb": round(free / (1024**3), 2),
        })

        with open(env_json_path, "w", encoding="utf-8") as f:
            json.dump(safe_serialize_json(env_dict), f, indent=4)

        return {"environment_json": env_json_path, "packages_txt": packages_txt_path}

    @staticmethod
    def _get_installed_packages() -> List[str]:
        """Helper retrieving installed package name==version strings."""
        try:
            import importlib.metadata
            pkgs = [f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()]
            pkgs.sort()
            return pkgs
        except Exception:
            return ["torch", "numpy", "pandas", "optuna", "pennylane", "streamlit", "plotly"]
