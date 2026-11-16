"""
Desktop Application Entry Point for Aegis MLOps Control Center (Task 7.4).

Defines DashboardApp initializing QApplication and displaying DashboardWindow.
"""

import sys
from pathlib import Path
from typing import Optional, List

# Add project root directory to sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from app.dashboard.main_window import DashboardWindow
from app.dashboard.dashboard_controller import DashboardController


class DashboardApp:
    """
    QApplication Lifecycle Manager for Aegis PySide6 Desktop Control Center.
    """

    def __init__(self, sys_argv: Optional[List[str]] = None):
        self.qapp = QApplication.instance() or QApplication(sys_argv or sys.argv)
        self.controller = DashboardController()
        self.main_window = DashboardWindow(controller=self.controller)

    def run(self) -> int:
        """Shows main window and enters Qt application event loop."""
        self.main_window.show()
        return self.qapp.exec()


def main():
    """CLI launcher command."""
    app = DashboardApp()
    sys.exit(app.run())


if __name__ == "__main__":
    main()
