"""
Dashboard Controller Module for Aegis MLOps Control Center (Task 7.4).

Defines DashboardController state manager connecting UI events, background monitoring threads,
notification events, logging console, and core Aegis framework components.
"""

from typing import Dict, Any, Optional
from PySide6.QtCore import QObject, Signal

from app.dashboard.realtime_monitor import RealtimeMonitorWorker
from app.dashboard.notification_center import NotificationCenter
from app.dashboard.theme import ThemeManager


class DashboardController(QObject):
    """
    Central Controller and Event Hub for PySide6 MLOps Control Center.
    """

    status_changed = Signal(str)

    def __init__(self, theme_manager: Optional[ThemeManager] = None):
        super().__init__()
        self.theme_manager = theme_manager or ThemeManager()
        self.notification_center = NotificationCenter()
        self.monitor_worker = RealtimeMonitorWorker(interval_seconds=1.0)

        self._active_training = False
        self._current_page = "dashboard"

    def start_background_monitoring(self) -> None:
        """Starts real-time background telemetry QThread worker."""
        if not self.monitor_worker.isRunning():
            self.monitor_worker.start()
            self.notification_center.notify("System Online", "Hardware telemetry monitor initialized at 1Hz.", "INFO")

    def stop_background_monitoring(self) -> None:
        """Stops background telemetry thread."""
        if self.monitor_worker.isRunning():
            self.monitor_worker.stop()

    def handle_start_training(self) -> Dict[str, Any]:
        """Handles training start action."""
        self._active_training = True
        self.status_changed.emit("TRAINING")
        self.notification_center.notify("Training Started", "Hybrid Quantum AI model training initiated.", "SUCCESS")
        return {"status": "TRAINING", "epoch": 1, "max_epochs": 100}

    def handle_pause_training(self) -> Dict[str, Any]:
        """Handles training pause action."""
        self._active_training = False
        self.status_changed.emit("PAUSED")
        self.notification_center.notify("Training Paused", "Training execution paused.", "WARNING")
        return {"status": "PAUSED"}

    def handle_stop_training(self) -> Dict[str, Any]:
        """Handles training stop action."""
        self._active_training = False
        self.status_changed.emit("IDLE")
        self.notification_center.notify("Training Stopped", "Training pipeline stopped by user.", "INFO")
        return {"status": "IDLE"}
