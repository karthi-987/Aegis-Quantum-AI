"""
Event System Module for Aegis Quantum AI (Task 7.7).

Defines PluginEventType, PluginEvent, and PluginEventBus pub/sub event engine.
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, List, Optional, Callable


class PluginEventType(str, Enum):
    """Supported Event Types for Plugin System."""
    APPLICATION_STARTED = "application_started"
    TRAINING_STARTED = "training_started"
    TRAINING_FINISHED = "training_finished"
    EPOCH_COMPLETED = "epoch_completed"
    EVALUATION_COMPLETED = "evaluation_completed"
    INFERENCE_COMPLETED = "inference_completed"
    BENCHMARK_FINISHED = "benchmark_finished"
    PLUGIN_LOADED = "plugin_loaded"
    PLUGIN_UNLOADED = "plugin_unloaded"
    DATASET_LOADED = "dataset_loaded"
    CHECKPOINT_SAVED = "checkpoint_saved"
    DASHBOARD_OPENED = "dashboard_opened"
    CUSTOM = "custom"


@dataclass
class PluginEvent:
    """Dataclass holding event payload."""
    event_type: Union[PluginEventType, str]
    payload: Dict[str, Any] = field(default_factory=dict)
    sender: str = "core"
    timestamp: float = field(default_factory=time.time)


class PluginEventBus:
    """
    Publish-Subscribe Event Engine with Priority Subscriptions.
    """

    def __init__(self):
        # Map event_type -> List[Tuple[priority, callback]]
        self.subscribers: Dict[str, List[Tuple[int, Callable[[PluginEvent], None]]]] = {}

    def subscribe(self, event_type: Union[PluginEventType, str], callback: Callable[[PluginEvent], None], priority: int = 10) -> None:
        """Subscribes callback function to event_type with priority (lower number = higher priority)."""
        key = event_type.value if isinstance(event_type, PluginEventType) else str(event_type)
        if key not in self.subscribers:
            self.subscribers[key] = []
        self.subscribers[key].append((priority, callback))
        self.subscribers[key].sort(key=lambda item: item[0])

    def unsubscribe(self, event_type: Union[PluginEventType, str], callback: Callable[[PluginEvent], None]) -> bool:
        """Unsubscribes callback from event_type."""
        key = event_type.value if isinstance(event_type, PluginEventType) else str(event_type)
        if key in self.subscribers:
            orig_len = len(self.subscribers[key])
            self.subscribers[key] = [item for item in self.subscribers[key] if item[1] != callback]
            return len(self.subscribers[key]) < orig_len
        return False

    def publish(self, event: PluginEvent) -> int:
        """Publishes event to all registered subscribers in priority order."""
        key = event.event_type.value if isinstance(event.event_type, PluginEventType) else str(event.event_type)
        count = 0

        # Notify specific subscribers
        if key in self.subscribers:
            for _, cb in self.subscribers[key]:
                try:
                    cb(event)
                    count += 1
                except Exception:
                    pass

        # Notify global "*" subscribers
        if "*" in self.subscribers:
            for _, cb in self.subscribers["*"]:
                try:
                    cb(event)
                    count += 1
                except Exception:
                    pass

        return count
