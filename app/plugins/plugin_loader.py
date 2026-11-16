"""
Plugin Loader Module for Aegis Quantum AI (Task 7.7).

Defines PluginLoader for dynamic module importing, lazy loading, and namespace isolation.
"""

import importlib.util
import os
import sys
from typing import Dict, Any, Optional, Type
from app.plugins.plugin_interface import BasePlugin
from app.plugins.plugin_registry import PluginMetadata


class PluginLoader:
    """
    Dynamic Import Engine for Python Plugin Modules.
    """

    def __init__(self):
        self.loaded_modules: Dict[str, Any] = {}
        self.loaded_instances: Dict[str, BasePlugin] = {}

    def load_plugin_from_path(self, metadata: PluginMetadata, plugin_dir: str) -> Optional[BasePlugin]:
        """
        Dynamically imports Python file from directory and instantiates main plugin class.
        """
        entry_file = os.path.join(plugin_dir, metadata.entry_point)
        if not os.path.exists(entry_file):
            return None

        module_name = f"aegis_plugin_{metadata.plugin_id}"

        try:
            spec = importlib.util.spec_from_file_location(module_name, entry_file)
            if spec is None or spec.loader is None:
                return None

            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

            # Search for subclass of BasePlugin inside imported module
            plugin_class: Optional[Type[BasePlugin]] = None
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (
                    isinstance(attr, type)
                    and issubclass(attr, BasePlugin)
                    and attr is not BasePlugin
                    and getattr(attr, "__module__", None) == module_name
                ):
                    plugin_class = attr
                    break

            if plugin_class is None:
                return None

            instance = plugin_class()
            self.loaded_modules[metadata.plugin_id] = module
            self.loaded_instances[metadata.plugin_id] = instance
            return instance
        except Exception:
            return None

    def unload_plugin(self, plugin_id: str) -> bool:
        """Unloads plugin instance and removes from sys.modules."""
        if plugin_id in self.loaded_instances:
            inst = self.loaded_instances.pop(plugin_id)
            try:
                inst.shutdown()
            except Exception:
                pass

        module_name = f"aegis_plugin_{plugin_id}"
        if module_name in sys.modules:
            del sys.modules[module_name]

        if plugin_id in self.loaded_modules:
            del self.loaded_modules[plugin_id]
            return True
        return False
