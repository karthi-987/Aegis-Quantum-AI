"""
Plugin Manager Module for Aegis Quantum AI (Task 7.7).

Defines PluginManager central controller managing discovery, loading, unloading, enabling, disabling, and lifecycle status.
"""

import json
import os
from typing import Dict, Any, List, Optional
from app.plugins.plugin_registry import PluginRegistry, PluginMetadata
from app.plugins.plugin_loader import PluginLoader
from app.plugins.plugin_validator import PluginValidator
from app.plugins.plugin_sandbox import PluginSandbox
from app.plugins.plugin_config import PluginConfigManager
from app.plugins.event_system import PluginEventBus, PluginEvent, PluginEventType
from app.plugins.hook_manager import HookManager
from app.plugins.extension_api import ExtensionAPI
from app.plugins.plugin_interface import BasePlugin


class PluginManager:
    """
    Central Controller Engine for Aegis Quantum AI Offline Plugin Framework.
    """

    def __init__(self, plugins_dir: str = "app/plugins/installed", registry_file: str = "app/plugins/plugins_registry.json"):
        self.plugins_dir = plugins_dir
        os.makedirs(self.plugins_dir, exist_ok=True)

        self.registry = PluginRegistry(registry_file=registry_file)
        self.loader = PluginLoader()
        self.validator = PluginValidator()
        self.sandbox = PluginSandbox()
        self.config_manager = PluginConfigManager()
        self.event_bus = PluginEventBus()
        self.hook_manager = HookManager()
        self.extension_api = ExtensionAPI(event_bus=self.event_bus)

        self.active_plugins: Dict[str, BasePlugin] = {}

    def discover_plugins(self) -> List[PluginMetadata]:
        """Discovers all plugin directories containing plugin.json manifests."""
        discovered = []

        if not os.path.exists(self.plugins_dir):
            return discovered

        for entry in os.listdir(self.plugins_dir):
            sub_dir = os.path.join(self.plugins_dir, entry)
            if os.path.isdir(sub_dir):
                manifest = os.path.join(sub_dir, "plugin.json")
                if os.path.exists(manifest):
                    try:
                        with open(manifest, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        meta = PluginMetadata.from_dict(data)
                        self.registry.register(meta)
                        discovered.append(meta)
                    except Exception:
                        pass

        return discovered

    def load_plugin(self, plugin_id: str) -> bool:
        """Loads and initializes specified plugin."""
        meta = self.registry.get(plugin_id)
        if meta is None or not meta.enabled:
            return False

        p_dir = os.path.join(self.plugins_dir, plugin_id)
        val = self.validator.validate_directory(p_dir, meta)
        if not val.valid:
            return False

        inst = self.loader.load_plugin_from_path(meta, p_dir)
        if inst is None:
            return False

        # Initialize safely inside sandbox
        res = self.sandbox.execute_safely(inst.initialize, {"api": self.extension_api})
        if not res.success:
            self.loader.unload_plugin(plugin_id)
            return False

        self.active_plugins[plugin_id] = inst
        self.event_bus.publish(PluginEvent(event_type=PluginEventType.PLUGIN_LOADED, payload={"plugin_id": plugin_id}))
        return True

    def unload_plugin(self, plugin_id: str) -> bool:
        """Unloads plugin and terminates instance."""
        if plugin_id not in self.active_plugins:
            return False

        inst = self.active_plugins.pop(plugin_id)
        self.sandbox.execute_safely(inst.shutdown)

        self.loader.unload_plugin(plugin_id)
        self.event_bus.publish(PluginEvent(event_type=PluginEventType.PLUGIN_UNLOADED, payload={"plugin_id": plugin_id}))
        return True

    def enable_plugin(self, plugin_id: str) -> bool:
        """Enables plugin in registry and loads it."""
        meta = self.registry.get(plugin_id)
        if meta:
            meta.enabled = True
            self.registry.save_registry()
            return self.load_plugin(plugin_id)
        return False

    def disable_plugin(self, plugin_id: str) -> bool:
        """Disables plugin in registry and unloads it."""
        meta = self.registry.get(plugin_id)
        if meta:
            meta.enabled = False
            self.registry.save_registry()
            self.unload_plugin(plugin_id)
            return True
        return False

    def reload_plugin(self, plugin_id: str) -> bool:
        """Reloads active plugin."""
        self.unload_plugin(plugin_id)
        return self.load_plugin(plugin_id)

    def list_plugins(self) -> List[PluginMetadata]:
        """Returns list of registered plugin metadata."""
        return self.registry.list_all()

    def plugin_status(self, plugin_id: str) -> Dict[str, Any]:
        """Returns runtime status dictionary for plugin."""
        meta = self.registry.get(plugin_id)
        is_active = plugin_id in self.active_plugins
        return {
            "plugin_id": plugin_id,
            "registered": meta is not None,
            "enabled": meta.enabled if meta else False,
            "loaded": is_active,
            "metadata": meta.to_dict() if meta else None,
        }
