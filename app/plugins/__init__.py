"""
Aegis Quantum AI — Plugin & Extension Framework Package (Task 7.7).

Public API surface for plugin infrastructure.
"""

from app.plugins.plugin_interface import (
    BasePlugin,
    DatasetPlugin,
    ModelPlugin,
    VisualizationPlugin,
    ReportPlugin,
    TrainingPlugin,
    EvaluationPlugin,
    DashboardWidgetPlugin,
    BenchmarkPlugin,
    PluginCategory,
)

from app.plugins.plugin_registry import PluginRegistry, PluginMetadata
from app.plugins.plugin_loader import PluginLoader
from app.plugins.plugin_validator import PluginValidator, ValidationReport
from app.plugins.plugin_sandbox import PluginSandbox, SandboxResult
from app.plugins.plugin_config import PluginConfigManager
from app.plugins.plugin_installer import PluginInstaller
from app.plugins.plugin_uninstaller import PluginUninstaller
from app.plugins.extension_api import ExtensionAPI
from app.plugins.event_system import PluginEventBus, PluginEvent, PluginEventType
from app.plugins.hook_manager import HookManager, HookType
from app.plugins.builtin_plugins import (
    SampleDatasetPlugin,
    SampleVisualizationPlugin,
    SampleModelPlugin,
    SampleReportPlugin,
)
from app.plugins.plugin_utils import PluginUtils
from app.plugins.plugin_manager import PluginManager

__all__ = [
    "BasePlugin",
    "DatasetPlugin",
    "ModelPlugin",
    "VisualizationPlugin",
    "ReportPlugin",
    "TrainingPlugin",
    "EvaluationPlugin",
    "DashboardWidgetPlugin",
    "BenchmarkPlugin",
    "PluginCategory",
    "PluginRegistry",
    "PluginMetadata",
    "PluginLoader",
    "PluginValidator",
    "ValidationReport",
    "PluginSandbox",
    "SandboxResult",
    "PluginConfigManager",
    "PluginInstaller",
    "PluginUninstaller",
    "ExtensionAPI",
    "PluginEventBus",
    "PluginEvent",
    "PluginEventType",
    "HookManager",
    "HookType",
    "SampleDatasetPlugin",
    "SampleVisualizationPlugin",
    "SampleModelPlugin",
    "SampleReportPlugin",
    "PluginUtils",
    "PluginManager",
]
