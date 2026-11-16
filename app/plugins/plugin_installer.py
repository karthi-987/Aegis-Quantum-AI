"""
Plugin Installer Module for Aegis Quantum AI (Task 7.7).

Defines PluginInstaller installing plugins from directories or ZIP archives into installed plugins directory.
"""

import json
import os
import shutil
import zipfile
from typing import Dict, Any, Optional
from app.plugins.plugin_registry import PluginRegistry, PluginMetadata
from app.plugins.plugin_validator import PluginValidator


class PluginInstaller:
    """
    Installation Engine for Plugins from Folders or ZIP Packages.
    """

    def __init__(self, target_dir: str = "app/plugins/installed", registry: Optional[PluginRegistry] = None):
        self.target_dir = target_dir
        self.registry = registry or PluginRegistry()
        os.makedirs(self.target_dir, exist_ok=True)

    def install_from_directory(self, source_dir: str) -> Optional[PluginMetadata]:
        """Installs plugin from uncompressed directory containing manifest plugin.json."""
        manifest_path = os.path.join(source_dir, "plugin.json")
        if not os.path.exists(manifest_path):
            return None

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                meta_dict = json.load(f)

            meta = PluginMetadata.from_dict(meta_dict)
            val = PluginValidator.validate_directory(source_dir, meta)
            if not val.valid:
                return None

            dest_dir = os.path.join(self.target_dir, meta.plugin_id)
            if os.path.exists(dest_dir):
                shutil.rmtree(dest_dir)

            shutil.copytree(source_dir, dest_dir)
            self.registry.register(meta)
            return meta
        except Exception:
            return None

    def install_from_zip(self, zip_path: str) -> Optional[PluginMetadata]:
        """Installs plugin from ZIP file containing manifest plugin.json."""
        if not os.path.exists(zip_path):
            return None

        temp_extract = os.path.join(self.target_dir, "_temp_extract")
        if os.path.exists(temp_extract):
            shutil.rmtree(temp_extract)

        try:
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(temp_extract)

            meta = self.install_from_directory(temp_extract)
            shutil.rmtree(temp_extract)
            return meta
        except Exception:
            if os.path.exists(temp_extract):
                shutil.rmtree(temp_extract)
            return None
