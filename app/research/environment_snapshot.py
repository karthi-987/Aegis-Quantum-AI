"""
Environment Snapshot Module for Aegis Quantum AI (Task 6.7 - Module 5).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Exports complete Python environment snapshots:
- requirements.txt
- conda_environment.yml
- pip_freeze.txt
- system_info.json
"""

import os
import sys
import subprocess
from typing import Dict, Any, Optional

from app.research.metadata_collector import MetadataCollector
from app.research.research_utils import safe_write_file, safe_write_json, safe_write_yaml, ensure_dir


class EnvironmentSnapshot:
    """
    Python & System Environment Snapshot exporter.
    """

    @classmethod
    def get_pip_freeze(cls) -> str:
        """Captures `pip freeze` output."""
        try:
            return subprocess.check_output([sys.executable, "-m", "pip", "freeze"], stderr=subprocess.DEVNULL).decode()
        except Exception:
            return "# Failed to capture pip freeze"

    @classmethod
    def export_snapshot(cls, output_dir: str) -> Dict[str, str]:
        """
        Exports requirements.txt, conda_environment.yml, pip_freeze.txt, and system_info.json.
        """
        ensure_dir(output_dir)
        paths = {}

        # 1. Pip freeze
        freeze_content = cls.get_pip_freeze()
        freeze_path = os.path.join(output_dir, "pip_freeze.txt")
        safe_write_file(freeze_content, freeze_path)
        paths["pip_freeze"] = freeze_path

        # 2. requirements.txt
        req_path = os.path.join(output_dir, "requirements.txt")
        safe_write_file(freeze_content, req_path)
        paths["requirements"] = req_path

        # 3. conda_environment.yml
        conda_data = {
            "name": "aegis_quantum_env",
            "channels": ["defaults", "conda-forge", "pytorch"],
            "dependencies": [
                f"python={sys.version.split()[0]}",
                "pip",
                {"pip": [line.strip() for line in freeze_content.splitlines() if line and not line.startswith("#")][:30]}
            ]
        }
        conda_path = os.path.join(output_dir, "conda_environment.yml")
        safe_write_yaml(conda_data, conda_path)
        paths["conda_env"] = conda_path

        # 4. system_info.json
        meta = MetadataCollector.collect_metadata()
        sys_path = os.path.join(output_dir, "system_info.json")
        safe_write_json(meta, sys_path)
        paths["system_info"] = sys_path

        return paths
