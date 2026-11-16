# Plugin & Extension Framework (Offline)

## 1. Architectural Overview

The **Plugin & Extension Framework** (`app/plugins/`) transforms **Aegis Quantum AI** into an extensible, modular research platform. Researchers can develop, package, install, execute, and uninstall custom plugins dynamically at runtime without modifying the core source code. Everything operates 100% offline with zero cloud dependencies.

```
+-----------------------------------------------------------------------------------+
|                        Plugin & Extension Framework Architecture                  |
|                              (app/plugins/ Package)                               |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  * PluginManager      --> Central controller orchestrating lifecycle & status      |
|  * PluginLoader       --> Dynamic importlib loader with isolated namespaces       |
|  * PluginRegistry     --> Persistent JSON registry tracking metadata and status   |
|  * PluginInterface    --> Abstract base classes (Dataset, Model, Vis, Report...)  |
|  * PluginValidator    --> API compatibility and metadata pre-flight validator     |
|  * PluginSandbox      --> Exception isolation & execution safety wrapper           |
|  * PluginConfigManager--> JSON/YAML per-plugin configuration file manager         |
|  * PluginInstaller    --> Folder and ZIP package installer with backups           |
|  * PluginUninstaller  --> Safe asset remover and registry cleanup engine          |
|  * ExtensionAPI       --> Developer accessors for custom models, datasets, etc.   |
|  * PluginEventBus     --> Pub/Sub event system with priority subscriptions        |
|  * HookManager        --> Pre/post operation hook injection engine                |
|  * PluginUtils        --> Checksum, semver parsing, and ZIP packing helpers       |
|  * Built-in Plugins   --> Reference templates (Dataset, Model, Vis, Report)       |
|                                                                                   |
+-----------------------------------------------------------------------------------+
```

---

## 2. Architecture & Design Patterns

### Component Diagram

```plantuml
@startuml
package "app.plugins" {
    [PluginManager] --> [PluginRegistry]
    [PluginManager] --> [PluginLoader]
    [PluginManager] --> [PluginValidator]
    [PluginManager] --> [PluginSandbox]
    [PluginManager] --> [PluginConfigManager]
    [PluginManager] --> [PluginEventBus]
    [PluginManager] --> [HookManager]

    [PluginLoader] --> [PluginInterface]
    [PluginInstaller] --> [PluginRegistry]
    [PluginInstaller] --> [PluginValidator]
    [PluginUninstaller] --> [PluginRegistry]
    [ExtensionAPI] --> [PluginEventBus]
}

package "External Plugins" {
    [SampleDatasetPlugin] ..> [PluginInterface]
    [SampleModelPlugin] ..> [PluginInterface]
    [SampleVisualizationPlugin] ..> [PluginInterface]
    [SampleReportPlugin] ..> [PluginInterface]
}
@fontname "Consolas"
@enduml
```

---

## 3. Module Specifications

| Module File | Key Class / Interface | Description |
| :--- | :--- | :--- |
| `plugin_interface.py` | `BasePlugin`, `DatasetPlugin`, `ModelPlugin`, `VisualizationPlugin`, `ReportPlugin`, `TrainingPlugin`, `EvaluationPlugin`, `DashboardWidgetPlugin`, `BenchmarkPlugin` | Abstract base classes for all plugin types. |
| `plugin_registry.py` | `PluginMetadata`, `PluginRegistry` | Dataclass metadata and persistent JSON registry engine. |
| `plugin_loader.py` | `PluginLoader` | Dynamic Python module loader using `importlib`. |
| `plugin_validator.py` | `PluginValidator`, `ValidationReport` | Metadata verification and pre-flight validation checks. |
| `plugin_sandbox.py` | `PluginSandbox`, `SandboxResult` | Exception isolation and safe execution wrapper. |
| `plugin_config.py` | `PluginConfigManager` | Per-plugin configuration loader and JSON/YAML manager. |
| `plugin_installer.py` | `PluginInstaller` | Installer supporting uncompressed directories and `.zip` archives. |
| `plugin_uninstaller.py` | `PluginUninstaller` | Asset removal and registry cleanup engine. |
| `extension_api.py` | `ExtensionAPI` | Developer accessors to register custom models, datasets, metrics, and widgets. |
| `event_system.py` | `PluginEventType`, `PluginEvent`, `PluginEventBus` | Application lifecycle Pub/Sub event engine. |
| `hook_manager.py` | `HookType`, `HookManager` | Pre/post-operation hook callback injection engine. |
| `builtin_plugins.py` | `SampleDatasetPlugin`, `SampleVisualizationPlugin`, `SampleModelPlugin`, `SampleReportPlugin` | Reference sample plugin implementations. |
| `plugin_utils.py` | `PluginUtils` | Checksum calculations, semver comparisons, and ZIP packing static helpers. |
| `plugin_manager.py` | `PluginManager` | Top-level controller managing discovery, loading, unloading, enabling, and disabling. |

---

## 4. Developer Guide: Creating a Custom Plugin

### Step 1: Create `plugin.json`
```json
{
  "plugin_id": "my_custom_model",
  "name": "My Custom Model Plugin",
  "author": "Researcher",
  "version": "1.0.0",
  "description": "Registers custom ResNet hybrid model.",
  "category": "model",
  "entry_point": "plugin.py",
  "enabled": true
}
```

### Step 2: Implement `plugin.py`
```python
from app.plugins.plugin_interface import ModelPlugin
import torch.nn as nn

class MyCustomModelPlugin(ModelPlugin):
    def initialize(self, context=None) -> bool:
        return True

    def execute(self, inputs=None):
        return {"model": self.build_model(inputs or {})}

    def shutdown(self) -> bool:
        return True

    def metadata(self):
        return {"plugin_id": "my_custom_model", "name": "My Custom Model"}

    def build_model(self, model_config):
        return nn.Sequential(nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 2))
```

---

## 5. Verification & Testing Summary

The test suite in `tests/test_plugins.py` achieves **100% pass rate (55/55 passed)**.

### Execution Command
```bash
python -m pytest tests/test_plugins.py -v
```

```
============================= 55 passed in 1.09s ==============================
```
