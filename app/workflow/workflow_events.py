"""
Workflow Event Bus Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowEventType Enum, WorkflowEvent dataclass, and WorkflowEventBus pub/sub event engine.
"""

from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Dict, Any, List, Callable, Optional, Union


class WorkflowEventType(str, Enum):
    """Workflow Event Types Enum."""
    WORKFLOW_STARTED = "WORKFLOW_STARTED"
    WORKFLOW_PAUSED = "WORKFLOW_PAUSED"
    WORKFLOW_RESUMED = "WORKFLOW_RESUMED"
    WORKFLOW_STOPPED = "WORKFLOW_STOPPED"
    WORKFLOW_CANCELLED = "WORKFLOW_CANCELLED"
    WORKFLOW_COMPLETED = "WORKFLOW_COMPLETED"
    WORKFLOW_FAILED = "WORKFLOW_FAILED"

    STAGE_STARTED = "STAGE_STARTED"
    STAGE_FINISHED = "STAGE_FINISHED"
    STAGE_FAILED = "STAGE_FAILED"
    STAGE_RETRYING = "STAGE_RETRYING"

    TRAINING_STARTED = "TRAINING_STARTED"
    TRAINING_PROGRESS = "TRAINING_PROGRESS"
    TRAINING_FINISHED = "TRAINING_FINISHED"

    EVALUATION_STARTED = "EVALUATION_STARTED"
    EVALUATION_FINISHED = "EVALUATION_FINISHED"

    BENCHMARK_STARTED = "BENCHMARK_STARTED"
    BENCHMARK_FINISHED = "BENCHMARK_FINISHED"

    CHECKPOINT_SAVED = "CHECKPOINT_SAVED"
    REPORT_GENERATED = "REPORT_GENERATED"
    DEPLOYMENT_FINISHED = "DEPLOYMENT_FINISHED"

    CUSTOM = "CUSTOM"


@dataclass
class WorkflowEvent:
    """Dataclass representing a workflow execution event."""
    event_type: WorkflowEventType
    workflow_id: str
    stage_name: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    payload: Dict[str, Any] = field(default_factory=dict)


class WorkflowEventBus:
    """
    Thread-Safe Publish-Subscribe Event Engine for Workflow Automation.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._listeners: Dict[str, List[Callable[[WorkflowEvent], None]]] = {}
        self._global_listeners: List[Callable[[WorkflowEvent], None]] = []

    def subscribe(self, event_type: Union[WorkflowEventType, str], callback: Callable[[WorkflowEvent], None]) -> None:
        """Subscribes callback function to a specific event type."""
        key = event_type.value if isinstance(event_type, WorkflowEventType) else str(event_type)
        with self._lock:
            if key not in self._listeners:
                self._listeners[key] = []
            if callback not in self._listeners[key]:
                self._listeners[key].append(callback)

    def subscribe_all(self, callback: Callable[[WorkflowEvent], None]) -> None:
        """Subscribes callback function to ALL workflow events."""
        with self._lock:
            if callback not in self._global_listeners:
                self._global_listeners.append(callback)

    def unsubscribe(self, callback: Callable[[WorkflowEvent], None]) -> None:
        """Unsubscribes callback function from all event queues."""
        with self._lock:
            for listeners in self._listeners.values():
                if callback in listeners:
                    listeners.remove(callback)
            if callback in self._global_listeners:
                self._global_listeners.remove(callback)

    def publish(self, event: WorkflowEvent) -> None:
        """Publishes event to all registered topic and global subscribers."""
        key = event.event_type.value
        callbacks_to_call = []
        with self._lock:
            if key in self._listeners:
                callbacks_to_call.extend(self._listeners[key])
            callbacks_to_call.extend(self._global_listeners)

        for cb in callbacks_to_call:
            try:
                cb(event)
            except Exception:
                pass
