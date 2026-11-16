"""
Notification Center Module for Aegis MLOps Control Center (Task 7.4).

Defines NotificationCenter managing desktop popups, event notifications, and history tracking.
"""

import datetime
from typing import Dict, Any, List, Optional
from PySide6.QtCore import QObject, Signal, Qt
from PySide6.QtWidgets import QWidget, QLabel, QHBoxLayout, QVBoxLayout, QFrame


class NotificationCenter(QObject):
    """
    Central Notification & Event Dispatcher for MLOps Control Center.
    """

    notification_emitted = Signal(dict)

    def __init__(self):
        super().__init__()
        self._history: List[Dict[str, Any]] = []

    def notify(self, title: str, message: str, level: str = "INFO") -> Dict[str, Any]:
        """
        Emits notification event and stores in history log.

        Parameters
        ----------
        title : str
        message : str
        level : str, default='INFO'

        Returns
        -------
        Dict[str, Any]
            Notification dictionary object.
        """
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        n_obj = {
            "title": title,
            "message": message,
            "level": level.upper(),
            "timestamp": timestamp,
        }
        self._history.append(n_obj)
        self.notification_emitted.emit(n_obj)
        return n_obj

    def get_history(self, level_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns notification history with optional level filter."""
        if not level_filter or level_filter.upper() == "ALL":
            return list(self._history)
        lvl = level_filter.upper()
        return [n for n in self._history if n["level"] == lvl]

    def clear_history(self) -> None:
        """Clears stored notification history."""
        self._history.clear()
