"""
Main Window Module for Aegis MLOps Control Center (Task 7.4).

Defines DashboardWindow QMainWindow containing Toolbar, Sidebar, Status Bar, Workspace StackedWidget,
Log Console & Telemetry Dock Widgets, Resizable Panels, and Keyboard Shortcuts.
"""

from typing import Dict, Any, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QStackedWidget,
    QToolBar,
    QStatusBar,
    QDockWidget,
    QLabel,
    QSplitter,
)
from PySide6.QtGui import QAction, QKeySequence, QIcon

from app.dashboard.navigation import NavigationSidebar
from app.dashboard.dashboard_controller import DashboardController
from app.dashboard.theme import ThemeManager
from app.dashboard.resources import DashboardResources
from app.dashboard.dashboard_utils import DashboardUtils
from app.dashboard.training_dashboard import TrainingDashboard
from app.dashboard.inference_dashboard import InferenceDashboard
from app.dashboard.experiment_dashboard import ExperimentDashboard
from app.dashboard.benchmark_dashboard import BenchmarkDashboard
from app.dashboard.evaluation_dashboard import EvaluationDashboard
from app.dashboard.dataset_dashboard import DatasetDashboard
from app.dashboard.checkpoint_dashboard import CheckpointDashboard
from app.dashboard.model_dashboard import ModelDashboard
from app.dashboard.hardware_dashboard import HardwareDashboard
from app.dashboard.settings_dashboard import SettingsDashboard
from app.dashboard.log_console import LogConsoleWidget


class OverviewDashboard(QWidget):
    """Overview Page Summary View."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        title = QLabel("📊 Aegis MLOps Executive Control Center Overview")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #cba6f7;")
        sub = QLabel("Select any module from the left navigation sidebar to manage training, inference, benchmarks, or datasets.")
        sub.setStyleSheet("font-size: 13px; color: #a6adc8;")
        layout.addWidget(title)
        layout.addWidget(sub)
        layout.addStretch()


class DashboardWindow(QMainWindow):
    """
    Main PySide6 QMainWindow Desktop Control Center.
    """

    def __init__(
        self,
        controller: Optional[DashboardController] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.controller = controller or DashboardController()
        self.theme_manager = self.controller.theme_manager

        self.setWindowTitle(DashboardResources.APP_TITLE)
        self.resize(1400, 900)

        # Apply QSS Theme
        self.setStyleSheet(self.theme_manager.get_stylesheet())
        self.theme_manager.register_listener(lambda t: self.setStyleSheet(self.theme_manager.get_stylesheet(t)))

        # Central Splitter Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Sidebar Navigation
        self.sidebar = NavigationSidebar()
        self.sidebar.page_changed.connect(self.switch_page)

        # Workspace Stacked Widget
        self.stacked_widget = QStackedWidget()
        self.pages: Dict[str, QWidget] = {
            "dashboard": OverviewDashboard(),
            "training": TrainingDashboard(),
            "inference": InferenceDashboard(),
            "experiments": ExperimentDashboard(),
            "benchmark": BenchmarkDashboard(),
            "evaluation": EvaluationDashboard(),
            "datasets": DatasetDashboard(),
            "checkpoints": CheckpointDashboard(),
            "models": ModelDashboard(),
            "hardware": HardwareDashboard(),
            "settings": SettingsDashboard(theme_manager=self.theme_manager),
            "logs": LogConsoleWidget(title="Global Log Console"),
        }

        # Add-Only Extension: CIC-IDS2017 Comparative Evaluation
        try:
            from app.dashboard.comparison_dashboard import CICComparisonDashboard
            self.pages["cic_comparison"] = CICComparisonDashboard()
            if hasattr(self.sidebar, "add_nav_item"):
                self.sidebar.add_nav_item("cic_comparison", "CIC Comparison", "🔬")
        except Exception:
            pass


        for page_key, page_widget in self.pages.items():
            self.stacked_widget.addWidget(page_widget)

        # Main Splitter
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.sidebar)
        self.splitter.addWidget(self.stacked_widget)
        self.splitter.setSizes([240, 1160])

        main_layout.addWidget(self.splitter)

        # Setup Components
        self._setup_toolbar()
        self._setup_statusbar()
        self._setup_dock_widgets()
        self._setup_shortcuts()

        # Connect Signals
        self.controller.monitor_worker.telemetry_updated.connect(self.hardware_page.update_telemetry)
        self.controller.monitor_worker.telemetry_updated.connect(self._on_telemetry_updated)
        self.controller.notification_center.notification_emitted.connect(self._on_notification)

        # Start Telemetry
        self.controller.start_background_monitoring()
        DashboardUtils.restore_window_state(self)

    @property
    def training_page(self) -> TrainingDashboard:
        return self.pages["training"]

    @property
    def hardware_page(self) -> HardwareDashboard:
        return self.pages["hardware"]

    @property
    def log_console(self) -> LogConsoleWidget:
        return self.pages["logs"]

    def _setup_toolbar(self) -> None:
        """Creates top main window toolbar."""
        toolbar = QToolBar("Main Controls")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        act_dashboard = QAction("📊 Dashboard", self)
        act_dashboard.triggered.connect(lambda: self.switch_page("dashboard"))

        act_training = QAction("⚡ Training", self)
        act_training.triggered.connect(lambda: self.switch_page("training"))

        act_inference = QAction("🔍 Inference", self)
        act_inference.triggered.connect(lambda: self.switch_page("inference"))

        act_hardware = QAction("🖥️ Hardware", self)
        act_hardware.triggered.connect(lambda: self.switch_page("hardware"))

        toolbar.addAction(act_dashboard)
        toolbar.addAction(act_training)
        toolbar.addAction(act_inference)
        toolbar.addAction(act_hardware)

    def _setup_statusbar(self) -> None:
        """Creates status bar."""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("System Ready | Offline Mode | IEEE 2800 Compliant")

    def _setup_dock_widgets(self) -> None:
        """Creates detachable log console dock widget."""
        self.log_dock = QDockWidget("Live Log Console", self)
        self.log_dock.setWidget(LogConsoleWidget(title="Bottom Dock Console"))
        self.addDockWidget(Qt.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()  # Hidden by default

    def _setup_shortcuts(self) -> None:
        """Connects keyboard shortcuts."""
        act_toggle_logs = QAction("Toggle Logs", self)
        act_toggle_logs.setShortcut(QKeySequence("Ctrl+L"))
        act_toggle_logs.triggered.connect(self._toggle_log_dock)
        self.addAction(act_toggle_logs)

    def switch_page(self, page_key: str) -> None:
        """Switches active view page in QStackedWidget."""
        if page_key in self.pages:
            idx = list(self.pages.keys()).index(page_key)
            self.stacked_widget.setCurrentIndex(idx)
            self.sidebar.set_active_page(page_key)

    def _toggle_log_dock(self) -> None:
        """Toggles visibility of bottom log dock widget."""
        self.log_dock.setVisible(not self.log_dock.isVisible())

    def _on_telemetry_updated(self, data: Dict[str, Any]) -> None:
        """Updates status bar message with live CPU & RAM usage."""
        cpu = data.get("cpu_percent", 0.0)
        ram = data.get("ram_percent", 0.0)
        self.status_bar.showMessage(f"System Online | CPU: {cpu:.1f}% | RAM: {ram:.1f}% | Mode: Offline")

    def _on_notification(self, notification: Dict[str, Any]) -> None:
        """Logs notification event into console."""
        msg = f"{notification.get('title')}: {notification.get('message')}"
        self.log_console.append_log(msg, level=notification.get("level", "INFO"))

    def closeEvent(self, event) -> None:
        """Saves window geometry and stops background threads on exit."""
        DashboardUtils.save_window_state(self)
        self.controller.stop_background_monitoring()
        event.accept()
