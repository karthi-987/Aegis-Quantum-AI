"""
Aegis Quantum AI — MLOps Desktop Control Center Package (Task 7.4).

Provides PySide6 desktop application components for offline AI lifecycle management.
"""

from app.dashboard.theme import ThemeManager
from app.dashboard.resources import DashboardResources
from app.dashboard.dashboard_utils import DashboardUtils
from app.dashboard.widgets import CardWidget, MetricCard, IconButton, StatusBadge, SearchFilterBar, TableHeader
from app.dashboard.charts import DashboardChartWidget
from app.dashboard.log_console import LogConsoleWidget
from app.dashboard.notification_center import NotificationCenter
from app.dashboard.realtime_monitor import RealtimeMonitorWorker
from app.dashboard.navigation import NavigationSidebar
from app.dashboard.dashboard_controller import DashboardController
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
from app.dashboard.main_window import DashboardWindow
from app.dashboard.dashboard_app import DashboardApp

__all__ = [
    "ThemeManager",
    "DashboardResources",
    "DashboardUtils",
    "CardWidget",
    "MetricCard",
    "IconButton",
    "StatusBadge",
    "SearchFilterBar",
    "TableHeader",
    "DashboardChartWidget",
    "LogConsoleWidget",
    "NotificationCenter",
    "RealtimeMonitorWorker",
    "NavigationSidebar",
    "DashboardController",
    "TrainingDashboard",
    "InferenceDashboard",
    "ExperimentDashboard",
    "BenchmarkDashboard",
    "EvaluationDashboard",
    "DatasetDashboard",
    "CheckpointDashboard",
    "ModelDashboard",
    "HardwareDashboard",
    "SettingsDashboard",
    "DashboardWindow",
    "DashboardApp",
]
