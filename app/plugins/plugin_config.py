"""
Plugin Configuration Module for Aegis Quantum AI (Task 7.7).

Defines PluginConfigManager handling per-plugin JSON/YAML configurations.
"""

import json
import os
from typing import Dict, Any, Optional


class PluginConfigManager:
    """
    Configuration Manager for Plugin Settings.
    """

    def __init__(self, config_dir: str = "app/plugins/configs"):
        self.config_dir = config_dir
        os.makedirs(self.config_dir, exist_ok=True)

    def get_config_path(self, plugin_id: str) -> str:
        """Returns configuration JSON file path for plugin."""
        return os.path.join(self.config_dir, f"{plugin_id}.json")

    def load_config(self, plugin_id: str, default_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Loads configuration from JSON or returns default."""
        path = self.get_config_path(plugin_id)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return default_config or {}

    def save_config(self, plugin_id: str, config: Dict[str, Any]) -> str:
        """Saves configuration dictionary to JSON file."""
        path = self.get_config_path(plugin_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        return path
