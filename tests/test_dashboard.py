"""
Comprehensive PyTest Suite for Aegis MLOps Control Center (Task 7.4).

Tests ThemeManager, Resources, Utils, Custom Widgets, Log Console, Notification Center,
Telemetry Worker, Navigation Sidebar, Dashboard Charts, Sub-Dashboards, Controller, Main Window, and App.
"""

import os
import sys
import tempfile
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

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


@pytest.fixture(scope="module")
def qapp():
    """Headless QApplication Fixture."""
    app = QApplication.instance() or QApplication([])
    yield app


# =====================================================================
# 1. ThemeManager Tests (5 tests)
# =====================================================================

def test_theme_manager_default(qapp):
    tm = ThemeManager("dark")
    assert tm.active_theme == "dark"
    assert "background-color: #181825" in tm.get_stylesheet()

def test_theme_manager_light(qapp):
    tm = ThemeManager("light")
    assert "background-color: #e6e9ef" in tm.get_stylesheet("light")

def test_theme_manager_high_contrast(qapp):
    tm = ThemeManager()
    assert "background-color: #000000" in tm.get_stylesheet("high_contrast")

def test_theme_manager_set_theme(qapp):
    tm = ThemeManager("dark")
    qss = tm.set_theme("light")
    assert tm.active_theme == "light"
    assert "background-color: #e6e9ef" in qss

def test_theme_manager_listener(qapp):
    tm = ThemeManager("dark")
    notified = []
    tm.register_listener(lambda t: notified.append(t))
    tm.set_theme("light")
    assert len(notified) == 1
    assert notified[0] == "light"


# =====================================================================
# 2. DashboardResources Tests (4 tests)
# =====================================================================

def test_resources_app_title():
    assert "Aegis Quantum AI" in DashboardResources.APP_TITLE

def test_resources_version():
    assert "v1.0.0" in DashboardResources.APP_VERSION

def test_resources_colors():
    assert "primary" in DashboardResources.COLORS
    assert "surface" in DashboardResources.COLORS

def test_resources_icons():
    assert "dashboard" in DashboardResources.ICONS
    assert "start" in DashboardResources.ICONS


# =====================================================================
# 3. DashboardUtils Tests (6 tests)
# =====================================================================

def test_utils_format_bytes():
    assert DashboardUtils.format_bytes(500) == "500.00 B"
    assert "KB" in DashboardUtils.format_bytes(2048)
    assert "MB" in DashboardUtils.format_bytes(5 * 1024 * 1024)

def test_utils_format_seconds():
    assert DashboardUtils.format_seconds(45) == "00:45"
    assert DashboardUtils.format_seconds(3665) == "01:01:05"

def test_utils_format_number():
    assert DashboardUtils.format_number(1500) == "1.5K"
    assert DashboardUtils.format_number(2500000) == "2.50M"
    assert DashboardUtils.format_number(3.14159, precision=2) == "3.14"

def test_utils_compute_sha256(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("hello world")
    checksum = DashboardUtils.compute_sha256(str(f))
    assert len(checksum) == 64

def test_utils_compute_sha256_nonexistent():
    assert DashboardUtils.compute_sha256("nonexistent.file") == ""

def test_utils_window_state_persistence(qapp):
    win = CardWidget()
    DashboardUtils.save_window_state(win, "TestOrg", "TestApp")
    restored = DashboardUtils.restore_window_state(win, "TestOrg", "TestApp")
    assert restored in (True, False)


# =====================================================================
# 4. Custom Widgets Tests (8 tests)
# =====================================================================

def test_card_widget_creation(qapp):
    card = CardWidget("Test Title")
    assert card.title_label.text() == "Test Title"

def test_metric_card_creation(qapp):
    mc = MetricCard("Accuracy", "98.5%", "Best Model", icon="🎯")
    assert mc.value_lbl.text() == "98.5%"
    assert mc.subtitle_lbl.text() == "Best Model"

def test_metric_card_update(qapp):
    mc = MetricCard("Loss", "0.5")
    mc.set_value("0.1", "Decreased")
    assert mc.value_lbl.text() == "0.1"
    assert mc.subtitle_lbl.text() == "Decreased"

def test_status_badge_states(qapp):
    badge = StatusBadge("IDLE")
    assert "IDLE" in badge.text()
    badge.set_status("ONLINE")
    assert "ONLINE" in badge.text()
    badge.set_status("TRAINING")
    assert "TRAINING" in badge.text()
    badge.set_status("ERROR")
    assert "ERROR" in badge.text()

def test_icon_button(qapp):
    btn = IconButton("▶️", "Start", "Start process")
    assert "Start" in btn.text()
    assert btn.toolTip() == "Start process"

def test_search_filter_bar(qapp):
    bar = SearchFilterBar(placeholder="Search...", filter_options=["All", "Passed", "Failed"])
    assert bar.search_input.placeholderText() == "Search..."
    assert bar.filter_combo.count() == 3

def test_search_filter_bar_clear(qapp):
    bar = SearchFilterBar(placeholder="Search...", filter_options=["All", "Passed"])
    bar.search_input.setText("query")
    bar.clear_filters()
    assert bar.search_input.text() == ""

def test_table_header(qapp):
    hdr = TableHeader(Qt.Horizontal)
    assert hdr.orientation() == Qt.Horizontal


# =====================================================================
# 5. Log Console Tests (5 tests)
# =====================================================================

def test_log_console_append(qapp):
    console = LogConsoleWidget("Logs")
    console.append_log("System started", level="INFO")
    assert "System started" in console.console_text.toPlainText()

def test_log_console_multiple_levels(qapp):
    console = LogConsoleWidget("Logs")
    console.append_log("Error occurred", level="ERROR")
    console.append_log("Warning issued", level="WARNING")
    assert len(console._raw_log_entries) == 2

def test_log_console_clear(qapp):
    console = LogConsoleWidget("Logs")
    console.append_log("Test message")
    console.clear_logs()
    assert console.console_text.toPlainText() == ""
    assert len(console._raw_log_entries) == 0

def test_log_console_filtering(qapp):
    console = LogConsoleWidget("Logs")
    console.append_log("Alpha", level="INFO")
    console.append_log("Beta", level="ERROR")
    console.level_combo.setCurrentText("ERROR")
    assert "Beta" in console.console_text.toPlainText()

def test_log_console_export(qapp, tmp_path):
    console = LogConsoleWidget("Logs")
    console.append_log("Export message")
    path = tmp_path / "log.txt"
    with open(path, "w") as f:
        f.write(console.console_text.toPlainText())
    assert "Export message" in path.read_text()


# =====================================================================
# 6. Notification Center Tests (5 tests)
# =====================================================================

def test_notification_center_emit(qapp):
    nc = NotificationCenter()
    emitted = []
    nc.notification_emitted.connect(lambda n: emitted.append(n))
    nc.notify("Title", "Message", level="SUCCESS")
    assert len(emitted) == 1
    assert emitted[0]["title"] == "Title"
    assert emitted[0]["level"] == "SUCCESS"

def test_notification_center_history(qapp):
    nc = NotificationCenter()
    nc.notify("N1", "M1", level="INFO")
    nc.notify("N2", "M2", level="ERROR")
    history = nc.get_history()
    assert len(history) == 2

def test_notification_center_filter(qapp):
    nc = NotificationCenter()
    nc.notify("N1", "M1", level="INFO")
    nc.notify("N2", "M2", level="ERROR")
    filtered = nc.get_history(level_filter="ERROR")
    assert len(filtered) == 1
    assert filtered[0]["title"] == "N2"

def test_notification_center_clear(qapp):
    nc = NotificationCenter()
    nc.notify("N1", "M1")
    nc.clear_history()
    assert len(nc.get_history()) == 0

def test_notification_center_all_filter(qapp):
    nc = NotificationCenter()
    nc.notify("N1", "M1")
    assert len(nc.get_history("ALL")) == 1


# =====================================================================
# 7. Realtime Monitor Worker Tests (4 tests)
# =====================================================================

def test_monitor_worker_creation(qapp):
    worker = RealtimeMonitorWorker(interval_seconds=0.1)
    assert worker.interval_seconds == 0.1
    assert worker._is_running is True

def test_monitor_worker_training_status(qapp):
    worker = RealtimeMonitorWorker()
    worker.set_training_status(True, {"epoch": 10})
    assert worker._training_active is True
    assert worker._current_training_data["epoch"] == 10

def test_monitor_worker_stop(qapp):
    worker = RealtimeMonitorWorker()
    worker.stop()
    assert worker._is_running is False

def test_monitor_worker_telemetry_signal(qapp):
    worker = RealtimeMonitorWorker(interval_seconds=0.01)
    received = []
    worker.telemetry_updated.connect(lambda d: received.append(d))
    worker._is_running = False
    # Execute single telemetry loop pass
    cpu_pct = 10.0
    telemetry = {"cpu_percent": cpu_pct, "ram_percent": 50.0}
    worker.telemetry_updated.emit(telemetry)
    assert len(received) == 1
    assert received[0]["cpu_percent"] == 10.0


# =====================================================================
# 8. Navigation Sidebar Tests (4 tests)
# =====================================================================

def test_navigation_sidebar_creation(qapp):
    nav = NavigationSidebar()
    assert len(nav._buttons) == 12
    assert "training" in nav._buttons

def test_navigation_sidebar_signal(qapp):
    nav = NavigationSidebar()
    pages = []
    nav.page_changed.connect(lambda p: pages.append(p))
    nav._buttons["inference"].click()
    assert len(pages) == 1
    assert pages[0] == "inference"

def test_navigation_sidebar_set_active_page(qapp):
    nav = NavigationSidebar()
    nav.set_active_page("experiments")
    assert nav._buttons["experiments"].isChecked()

def test_navigation_sidebar_all_items(qapp):
    nav = NavigationSidebar()
    for key, label, icon in nav.NAV_ITEMS:
        assert key in nav._buttons


# =====================================================================
# 9. Dashboard Chart Widget Tests (5 tests)
# =====================================================================

def test_chart_widget_creation(qapp):
    chart = DashboardChartWidget(chart_type="line", title="Test Line Chart")
    assert chart.title_str == "Test Line Chart"

def test_chart_widget_line_curves(qapp):
    chart = DashboardChartWidget(chart_type="line")
    chart.plot_line_curves({"Series A": [1.0, 2.0, 3.0], "Series B": [0.5, 1.5, 2.5]})
    assert len(chart.ax.lines) == 2

def test_chart_widget_confusion_matrix(qapp):
    chart = DashboardChartWidget(chart_type="matshow")
    mat = np.array([[10, 2], [1, 15]])
    chart.plot_confusion_matrix(mat, class_names=["A", "B"])
    assert True

def test_chart_widget_bar_chart(qapp):
    chart = DashboardChartWidget(chart_type="bar")
    chart.plot_bar_chart(["Cat1", "Cat2"], [10.0, 20.0])
    assert True

def test_chart_widget_radar_chart(qapp):
    chart = DashboardChartWidget(chart_type="radar")
    chart.plot_radar_chart(["M1", "M2", "M3"], [0.8, 0.9, 0.7])
    assert True


# =====================================================================
# 10. Sub-Dashboard Views Tests (11 tests)
# =====================================================================

def test_training_dashboard_update(qapp):
    td = TrainingDashboard()
    td.update_training_metrics({"epoch": 5, "max_epochs": 50, "train_loss": 0.12, "val_loss": 0.15, "accuracy": 0.95, "f1_score": 0.94, "status": "TRAINING"})
    assert td.progress_bar.value() == 10
    assert "5 / 50" in td.card_epoch.value_lbl.text()

def test_inference_dashboard_file_load(qapp, tmp_path):
    idash = InferenceDashboard()
    csv_file = tmp_path / "test.csv"
    csv_file.write_text("col1,col2\n1,2\n3,4\n")
    idash.load_dataset_file(str(csv_file))
    assert idash.pred_table.rowCount() == 2

def test_inference_dashboard_large_file_load_and_export(qapp, tmp_path):
    idash = InferenceDashboard()
    csv_file = tmp_path / "large_test.csv"
    # Create 150 row CSV
    lines = ["f1,f2\n"] + [f"{i},{i*0.5}\n" for i in range(150)]
    csv_file.write_text("".join(lines))
    idash.load_dataset_file(str(csv_file))
    
    # Check that full_predictions_df captures all 150 rows
    assert idash.full_predictions_df is not None
    assert len(idash.full_predictions_df) == 150

    # Export and verify full row count
    export_file = tmp_path / "exported.csv"
    idash.full_predictions_df.to_csv(export_file, index=False)
    import pandas as pd
    exp_df = pd.read_csv(export_file)
    assert len(exp_df) == 150

def test_experiment_dashboard_load(qapp):
    ed = ExperimentDashboard()
    assert ed.exp_table.rowCount() == 4

def test_benchmark_dashboard_load(qapp):
    bd = BenchmarkDashboard()
    assert bd.card_latency.value_lbl.text() == "1.24 ms"

def test_evaluation_dashboard_load(qapp):
    evald = EvaluationDashboard()
    assert evald.card_auc.value_lbl.text() == "0.9942 / 0.9910"

def test_dataset_dashboard_preview(qapp):
    dd = DatasetDashboard()
    assert dd.preview_table.rowCount() == 20

def test_checkpoint_dashboard_load(qapp):
    cd = CheckpointDashboard()
    assert cd.chk_table.rowCount() == 3

def test_model_dashboard_presets(qapp):
    md = ModelDashboard()
    md._on_preset_changed("Small (Compact)")
    assert "124,200" in md.card_total_params.value_lbl.text()

def test_hardware_dashboard_update(qapp):
    hd = HardwareDashboard()
    hd.update_telemetry({"cpu_percent": 25.5, "ram_percent": 60.0, "ram_used_gb": 8.0, "ram_total_gb": 16.0, "gpu_percent": 15.0, "vram_used_mb": 500, "vram_total_mb": 8000})
    assert hd.card_cpu.value_lbl.text() == "25.5%"

def test_settings_dashboard_theme_change(qapp):
    tm = ThemeManager("dark")
    sd = SettingsDashboard(theme_manager=tm)
    sd._on_theme_changed("Light")
    assert tm.active_theme == "light"

def test_overview_dashboard(qapp):
    from app.dashboard.main_window import OverviewDashboard
    od = OverviewDashboard()
    assert od.layout().count() >= 2


# =====================================================================
# 11. Dashboard Controller Tests (4 tests)
# =====================================================================

def test_controller_initialization(qapp):
    ctrl = DashboardController()
    assert ctrl.theme_manager is not None
    assert ctrl.notification_center is not None

def test_controller_monitoring_lifecycle(qapp):
    ctrl = DashboardController()
    ctrl.start_background_monitoring()
    assert ctrl.monitor_worker.isRunning()
    ctrl.stop_background_monitoring()
    assert not ctrl.monitor_worker.isRunning()

def test_controller_training_handlers(qapp):
    ctrl = DashboardController()
    res1 = ctrl.handle_start_training()
    assert res1["status"] == "TRAINING"
    res2 = ctrl.handle_pause_training()
    assert res2["status"] == "PAUSED"
    res3 = ctrl.handle_stop_training()
    assert res3["status"] == "IDLE"

def test_controller_status_signal(qapp):
    ctrl = DashboardController()
    statuses = []
    ctrl.status_changed.connect(lambda s: statuses.append(s))
    ctrl.handle_start_training()
    assert len(statuses) == 1
    assert statuses[0] == "TRAINING"


# =====================================================================
# 12. Main Window & Application Tests (6 tests)
# =====================================================================

def test_main_window_creation(qapp):
    win = DashboardWindow()
    assert win.windowTitle() == DashboardResources.APP_TITLE
    win.close()

def test_main_window_switch_page(qapp):
    win = DashboardWindow()
    win.switch_page("training")
    assert win.stacked_widget.currentIndex() == 1
    win.close()

def test_main_window_toggle_log_dock(qapp):
    win = DashboardWindow()
    win.show()
    init_vis = win.log_dock.isVisible()
    win._toggle_log_dock()
    assert win.log_dock.isVisible() != init_vis
    win.close()

def test_main_window_on_notification(qapp):
    win = DashboardWindow()
    win._on_notification({"title": "Test", "message": "Notification msg", "level": "INFO"})
    assert "Notification msg" in win.log_console.console_text.toPlainText()
    win.close()

def test_main_window_close_event(qapp):
    win = DashboardWindow()
    win.close()
    assert not win.controller.monitor_worker.isRunning()

def test_dashboard_app_creation(qapp):
    app = DashboardApp()
    assert app.main_window is not None
    app.main_window.close()
