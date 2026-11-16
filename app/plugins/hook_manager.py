"""
Hook Manager Module for Aegis Quantum AI (Task 7.7).

Defines HookType and HookManager for pre/post operation callback injection.
"""

from enum import Enum
from typing import Dict, Any, List, Optional, Callable
from app.plugins.plugin_sandbox import PluginSandbox


class HookType(str, Enum):
    """Supported Hook Types for Application Operations."""
    BEFORE_TRAINING = "before_training"
    AFTER_TRAINING = "after_training"
    BEFORE_EPOCH = "before_epoch"
    AFTER_EPOCH = "after_epoch"
    BEFORE_INFERENCE = "before_inference"
    AFTER_INFERENCE = "after_inference"
    BEFORE_DASHBOARD_RENDER = "before_dashboard_render"
    AFTER_DASHBOARD_RENDER = "after_dashboard_render"
    BEFORE_REPORT_EXPORT = "before_report_export"
    AFTER_REPORT_EXPORT = "after_report_export"


class HookManager:
    """
    Hook Injection & Execution Manager.
    """

    def __init__(self):
        self.hooks: Dict[str, List[Callable[..., Any]]] = {}

    def register_hook(self, hook_type: Union[HookType, str], callback: Callable[..., Any]) -> None:
        """Registers callback function for hook_type."""
        key = hook_type.value if isinstance(hook_type, HookType) else str(hook_type)
        if key not in self.hooks:
            self.hooks[key] = []
        self.hooks[key].append(callback)

    def execute_hook(self, hook_type: Union[HookType, str], *args, **kwargs) -> List[Any]:
        """Executes all callbacks registered for hook_type within sandbox isolation."""
        key = hook_type.value if isinstance(hook_type, HookType) else str(hook_type)
        results = []

        if key in self.hooks:
            for cb in self.hooks[key]:
                res = PluginSandbox.execute_safely(cb, *args, **kwargs)
                if res.success:
                    results.append(res.output)

        return results
