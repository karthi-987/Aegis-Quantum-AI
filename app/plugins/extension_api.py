"""
Extension API Module for Aegis Quantum AI (Task 7.7).

Defines ExtensionAPI exposing public core accessors and extension registration methods.
"""

from typing import Dict, Any, Optional, Callable
from app.plugins.event_system import PluginEventBus, PluginEvent, PluginEventType


class ExtensionAPI:
    """
    Public Developer API Surface for Aegis Quantum AI Plugins.
    """

    def __init__(self, event_bus: Optional[PluginEventBus] = None):
        self.event_bus = event_bus or PluginEventBus()
        self.custom_models: Dict[str, Any] = {}
        self.custom_datasets: Dict[str, Any] = {}
        self.custom_metrics: Dict[str, Callable] = {}
        self.custom_reports: Dict[str, Any] = {}
        self.custom_widgets: Dict[str, Any] = {}
        self.custom_benchmarks: Dict[str, Any] = {}

    def register_model(self, name: str, model_class_or_fn: Any) -> None:
        """Registers custom neural network or hybrid model architecture."""
        self.custom_models[name] = model_class_or_fn

    def register_dataset(self, name: str, dataset_loader_fn: Any) -> None:
        """Registers custom dataset loader function."""
        self.custom_datasets[name] = dataset_loader_fn

    def register_metric(self, name: str, metric_fn: Callable) -> None:
        """Registers custom evaluation metric calculation function."""
        self.custom_metrics[name] = metric_fn

    def register_report(self, name: str, report_generator_class: Any) -> None:
        """Registers custom report generator class."""
        self.custom_reports[name] = report_generator_class

    def register_dashboard_widget(self, name: str, widget_class: Any) -> None:
        """Registers custom PySide6 Dashboard UI widget class."""
        self.custom_widgets[name] = widget_class

    def register_benchmark(self, name: str, benchmark_fn: Any) -> None:
        """Registers custom hardware or quantum benchmark runner."""
        self.custom_benchmarks[name] = benchmark_fn

    def emit_event(self, event_type: str, payload: Dict[str, Any], sender: str = "plugin") -> int:
        """Emits event to application PluginEventBus."""
        ev = PluginEvent(event_type=event_type, payload=payload, sender=sender)
        return self.event_bus.publish(ev)
