"""
Plugin Uninstaller Module for Aegis Quantum AI (Task 7.7).

Defines PluginUninstaller for removing plugin assets and unregistering metadata.
"""

import os
import shutil
from typing import Optional
from app.plugins.plugin_registry import PluginRegistry


class PluginUninstaller:
    """
    Uninstallation Engine for Plugins.
    """

    def __init__(self, target_dir: str = "app/plugins/installed", registry: Optional[PluginRegistry] = None):
        self.target_dir = target_dir
        self.registry = registry or PluginRegistry()

    def uninstall(self, plugin_id: str) -> bool:
        """
        Uninstalls plugin by ID, removing directory and registry entry.

        Parameters
        ----------
        plugin_id : str

        Returns
        -------
        bool
            True if uninstalled successfully.
        """
        meta = self.registry.get(plugin_id)
        dest_dir = os.path.join(self.target_dir, plugin_id)

        try:
            if os.path.exists(dest_dir):
                shutil.rmtree(dest_dir)

            self.registry.unregister(plugin_id)
            return True
        except Exception:
            return False
