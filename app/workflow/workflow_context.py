"""
Workflow Context Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowContext thread-safe shared memory container holding artifacts across pipeline stages.
"""

from typing import Dict, Any, Optional
import threading


class WorkflowContext:
    """
    Thread-Safe Shared Memory Container passing artifacts between workflow execution stages.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._lock = threading.RLock()
        self.config: Dict[str, Any] = dict(config or {})

        # Subsystem Artifact References
        self.dataset: Any = None
        self.processed_data: Any = None
        self.model: Any = None
        self.trainer: Any = None
        self.evaluator: Any = None
        self.benchmark_results: Optional[Dict[str, Any]] = None
        self.experiment: Optional[Dict[str, Any]] = None
        self.reports: Dict[str, str] = {}
        self.export_paths: Dict[str, str] = {}
        self.deployment_info: Dict[str, Any] = {}

        # Generic Storage
        self._store: Dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        """Sets key-value pair in shared store thread-safely."""
        with self._lock:
            self._store[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Gets value for key from shared store thread-safely."""
        with self._lock:
            return self._store.get(key, default)

    def has(self, key: str) -> bool:
        """Checks if key exists in shared store thread-safely."""
        with self._lock:
            return key in self._store

    def delete(self, key: str) -> bool:
        """Deletes key from shared store thread-safely."""
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self) -> None:
        """Clears all stored generic key-value items thread-safely."""
        with self._lock:
            self._store.clear()
            self.reports.clear()
            self.export_paths.clear()

    def to_dict(self) -> Dict[str, Any]:
        """Returns metadata summary of context contents."""
        with self._lock:
            return {
                "has_dataset": self.dataset is not None,
                "has_model": self.model is not None,
                "has_trainer": self.trainer is not None,
                "has_evaluator": self.evaluator is not None,
                "has_benchmark": self.benchmark_results is not None,
                "has_experiment": self.experiment is not None,
                "reports_count": len(self.reports),
                "export_paths_count": len(self.export_paths),
                "stored_keys": list(self._store.keys()),
            }
