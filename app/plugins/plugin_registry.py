"""
Plugin Registry Module for Aegis Quantum AI (Task 7.7).

Defines PluginMetadata dataclass and PluginRegistry handling JSON persistence.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
from app.plugins.plugin_interface import PluginCategory


@dataclass
class PluginMetadata:
    """Dataclass holding plugin registration metadata."""
    plugin_id: str
    name: str
    author: str = "Unknown"
    version: str = "1.0.0"
    description: str = ""
    dependencies: List[str] = field(default_factory=list)
    category: str = PluginCategory.OTHER.value
    api_version: str = "1.0.0"
    entry_point: str = "plugin.py"
    enabled: bool = True
    installed_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Converts metadata instance to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PluginMetadata":
        """Instantiates PluginMetadata from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


class PluginRegistry:
    """
    JSON-Persistent Metadata Registry for Installed Plugins.
    """

    def __init__(self, registry_file: str = "app/plugins/plugins_registry.json"):
        self.registry_file = registry_file
        self.plugins: Dict[str, PluginMetadata] = {}
        self.load_registry()

    def load_registry(self) -> None:
        """Loads registry state from JSON file."""
        if os.path.exists(self.registry_file):
            try:
                with open(self.registry_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for pid, pdata in data.items():
                        self.plugins[pid] = PluginMetadata.from_dict(pdata)
            except Exception:
                self.plugins = {}

    def save_registry(self) -> None:
        """Persists registry state to JSON file."""
        os.makedirs(os.path.dirname(self.registry_file) or ".", exist_ok=True)
        data = {pid: meta.to_dict() for pid, meta in self.plugins.items()}
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def register(self, metadata: PluginMetadata) -> None:
        """Registers plugin metadata."""
        self.plugins[metadata.plugin_id] = metadata
        self.save_registry()

    def unregister(self, plugin_id: str) -> bool:
        """Unregisters plugin from registry."""
        if plugin_id in self.plugins:
            del self.plugins[plugin_id]
            self.save_registry()
            return True
        return False

    def get(self, plugin_id: str) -> Optional[PluginMetadata]:
        """Retrieves plugin metadata by ID."""
        return self.plugins.get(plugin_id)

    def list_all(self) -> List[PluginMetadata]:
        """Returns list of all registered plugin metadata."""
        return list(self.plugins.values())
