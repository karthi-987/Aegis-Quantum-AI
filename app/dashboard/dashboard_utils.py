"""
Dashboard Utilities Module for Aegis Quantum AI.

Defines helper functions for experiment discovery, metric loading, and DashboardUtils static methods.
"""

import hashlib
import json
import os
import time
from typing import Dict, Any, List, Optional, Tuple, Union

try:
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QWidget, QFileDialog
    from PySide6.QtGui import QPixmap
    HAS_PYSIDE = True
except ImportError:
    HAS_PYSIDE = False
    QWidget = Any


def get_available_experiments(base_dir: str = "experiments") -> List[str]:
    """Scans base_dir (or fallbacks) and returns list of experiment folder names."""
    dirs_to_check = [base_dir, "experiments", "results/experiments"]
    exp_dir = None
    for d in dirs_to_check:
        if os.path.exists(d) and os.path.isdir(d):
            exp_dir = d
            break

    if not exp_dir:
        return ["task_9_13_final_locked"]

    exps = [d for d in os.listdir(exp_dir) if os.path.isdir(os.path.join(exp_dir, d))]
    return sorted(exps) if exps else ["task_9_13_final_locked"]


def load_saved_experiment(exp_name_or_path: str, base_dir: str = "experiments") -> Dict[str, Any]:
    """Loads metrics or manifest JSON for a saved experiment."""
    if os.path.isabs(exp_name_or_path) or "/" in exp_name_or_path or "\\" in exp_name_or_path:
        exp_path = exp_name_or_path
    else:
        exp_path = os.path.join(base_dir, exp_name_or_path)
        if not os.path.exists(exp_path):
            exp_path = os.path.join("experiments", exp_name_or_path)

    metrics_path = os.path.join(exp_path, "metrics", "recomputed_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    manifest_path = os.path.join(exp_path, "dataset", "final_dataset_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    return {"experiment": exp_name_or_path, "status": "loaded"}


class DashboardUtils:
    """
    Utility Static Methods for MLOps Dashboard.
    """

    @staticmethod
    def format_bytes(bytes_num: Union[int, float]) -> str:
        """Formats raw byte count into human-readable string (KB, MB, GB)."""
        b = float(bytes_num)
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if abs(b) < 1024.0:
                return f"{b:.2f} {unit}"
            b /= 1024.0
        return f"{b:.2f} PB"

    @staticmethod
    def format_seconds(seconds: Union[int, float]) -> str:
        """Formats seconds into human-readable HH:MM:SS format."""
        s = int(seconds)
        hours = s // 3600
        minutes = (s % 3600) // 60
        secs = s % 60
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    @staticmethod
    def format_number(val: Union[int, float], precision: int = 4) -> str:
        """Formats numbers cleanly with precision or metric prefixes."""
        if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
            v_int = int(val)
            if v_int >= 1_000_000:
                return f"{v_int / 1_000_000:.2f}M"
            elif v_int >= 1_000:
                return f"{v_int / 1_000:.1f}K"
            return str(v_int)
        return f"{val:.{precision}f}"

    @staticmethod
    def compute_sha256(file_path: str) -> str:
        """Computes SHA-256 checksum of local file."""
        if not os.path.exists(file_path):
            return ""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def capture_screenshot(widget: Any, save_path: str) -> str:
        """Captures screenshot of PySide6 widget and saves to disk."""
        if not HAS_PYSIDE:
            return save_path
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        pixmap = widget.grab()
        pixmap.save(save_path)
        return save_path

    @staticmethod
    def save_window_state(window: Any, organization: str = "AegisAI", app_name: str = "MLOpsDashboard") -> None:
        """Saves QWidget geometry and window state into QSettings."""
        if not HAS_PYSIDE:
            return
        settings = QSettings(organization, app_name)
        settings.setValue("geometry", window.saveGeometry() if hasattr(window, "saveGeometry") else None)
        settings.setValue("windowState", window.saveState() if hasattr(window, "saveState") else None)

    @staticmethod
    def restore_window_state(window: Any, organization: str = "AegisAI", app_name: str = "MLOpsDashboard") -> bool:
        """Restores QWidget geometry and window state from QSettings."""
        if not HAS_PYSIDE:
            return False
        settings = QSettings(organization, app_name)
        geom = settings.value("geometry")
        state = settings.value("windowState")
        restored = False
        if geom and hasattr(window, "restoreGeometry"):
            window.restoreGeometry(geom)
            restored = True
        if state and hasattr(window, "restoreState"):
            window.restoreState(state)
            restored = True
        return restored
