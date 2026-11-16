# Offline MLOps Dashboard & Experiment Control Center (PySide6)

## 1. Architectural Overview

The **Offline MLOps Control Center** (`app/dashboard/`) is a desktop lifecycle control application built for **Aegis Quantum AI**. It provides an integrated offline interface for managing datasets, training quantum-classical hybrid models, performing desktop inference, tracking experiment histories, running hardware benchmarks, inspecting model architectures, managing checkpoints, and monitoring live telemetry.

The application operates entirely on local infrastructure with **zero cloud dependencies** (no internet, MLflow, or W&B required).

```
+-----------------------------------------------------------------------------------+
|                            Aegis MLOps Control Center                             |
|                               (PySide6 Desktop)                                  |
+-----------------------------------------------------------------------------------+
|  Navigation Sidebar  |                    Workspace Pages                         |
|  ------------------  |  --------------------------------------------------------  |
|  📊 Dashboard        |  ⚡ TrainingDashboard      |  🔍 InferenceDashboard         |
|  ⚡ Training         |  ------------------------  |  ---------------------------  |
|  🔍 Inference        |  • Live Loss/Acc Curves    |  • Drag & Drop File Loader    |
|  🧪 Experiments      |  • Hardware Metrics Cards  |  • Single & Batch Table       |
|  ⏱️ Benchmark        |  • Start/Pause/Stop       |  • Probability Distribution   |
|  📈 Evaluation       |  ------------------------  |  ---------------------------  |
|  📁 Datasets         |  🧪 ExperimentDashboard    |  ⏱️ BenchmarkDashboard        |
|  💾 Checkpoints      |  ------------------------  |  ---------------------------  |
|  🧠 Models           |  • Runs Table & Filtering  |  • Latency/Throughput KPI     |
|  🖥️ Hardware         |  • Compare Experiments     |  • Radar Resource Trade-off   |
|  ⚙️ Settings         |  ------------------------  |  ---------------------------  |
|  📜 Log Console      |  📁 DatasetDashboard       |  🖥️ HardwareDashboard         |
|                      |  • Preview First 50 Rows   |  • Live 1Hz CPU/RAM/GPU       |
+-----------------------------------------------------------------------------------+
|  Bottom Dock: Live Log Console  |  Status Bar: System Telemetry & Mode            |
+-----------------------------------------------------------------------------------+
```

---

## 2. Architecture & Design Patterns

### Component Architecture

```plantuml
@startuml
package "app.dashboard" {
    [DashboardApp] --> [DashboardWindow]
    [DashboardWindow] *-- [NavigationSidebar]
    [DashboardWindow] *-- [DashboardController]
    [DashboardWindow] *-- [QStackedWidget Workspace]
    [DashboardController] --> [RealtimeMonitorWorker]
    [DashboardController] --> [NotificationCenter]
    [DashboardController] --> [ThemeManager]

    package "Views" {
        [TrainingDashboard]
        [InferenceDashboard]
        [ExperimentDashboard]
        [BenchmarkDashboard]
        [EvaluationDashboard]
        [DatasetDashboard]
        [CheckpointDashboard]
        [ModelDashboard]
        [HardwareDashboard]
        [SettingsDashboard]
        [LogConsoleWidget]
    }

    [QStackedWidget Workspace] *-- "12" [Views]
}

package "app.ai & Core" {
    [AegisQuantumAI]
    [AegisTrainingEngine]
    [AegisExperimentManager]
}

[DashboardController] --> [AegisQuantumAI]
[DashboardController] --> [AegisTrainingEngine]
[DashboardController] --> [AegisExperimentManager]
@fontname "Consolas"
@enduml
```

---

## 3. Module Specifications

| Module File | Purpose & Responsibility |
| :--- | :--- |
| `dashboard_app.py` | QApplication launcher initializing Qt loop and setting main window state. |
| `main_window.py` | `DashboardWindow` containing toolbar, navigation sidebar, workspace stack, dock widgets, status bar, and keyboard shortcuts. |
| `navigation.py` | `NavigationSidebar` providing 1-click dynamic switching across all 11 view pages. |
| `dashboard_controller.py` | Event hub bridging PySide6 UI and core Aegis training/experiment backends. |
| `theme.py` | `ThemeManager` defining Dark, Light, and High Contrast QSS stylesheets. |
| `resources.py` | `DashboardResources` holding palette tokens, SVG unicode glyphs, and typography. |
| `dashboard_utils.py` | Helper routines for byte/seconds formatting, SHA256 checksums, QSettings window persistence, and screenshots. |
| `widgets.py` | Reusable UI components (`CardWidget`, `MetricCard`, `IconButton`, `StatusBadge`, `SearchFilterBar`, `TableHeader`). |
| `charts.py` | Embedded Matplotlib canvas (`DashboardChartWidget`) rendering real-time loss curves, heatmaps, and radar charts. |
| `realtime_monitor.py` | Asynchronous `QThread` worker (`RealtimeMonitorWorker`) polling hardware telemetry at 1Hz without UI freeze. |
| `notification_center.py` | `NotificationCenter` managing toast popups, event notifications, and severity filtering. |
| `log_console.py` | `LogConsoleWidget` scrolling log console supporting search, level filters, copy, and export. |
| `training_dashboard.py` | Live training curves, progress bar, hardware indicators, and execution controls (Start/Pause/Stop). |
| `inference_dashboard.py` | Drag-and-drop CSV/JSON loader, batch predictions table, confidence scores, and probability distribution. |
| `experiment_dashboard.py` | Searchable experiment table, side-by-side metric comparison, and history tracking. |
| `benchmark_dashboard.py` | Latency, throughput, memory, CPU/GPU, quantum vs classical timing radar/bar charts. |
| `evaluation_dashboard.py` | Confusion Matrix heatmap, ROC & PR curves, accuracy, precision, recall, F1, AUC, MCC, Kappa, Log Loss, and Brier score. |
| `dataset_dashboard.py` | Dataset browser, row preview table, missing values, class distributions, and folder import/export. |
| `checkpoint_dashboard.py` | Checkpoint list, best/latest badges, restore, delete, SHA256 verification, and export. |
| `model_dashboard.py` | Architecture presets (Small, Base, Large, Research, Custom), parameters, FLOPs, and layer breakdown. |
| `hardware_dashboard.py` | Live 1Hz telemetry graphs for CPU, RAM, Disk, GPU, VRAM, and system info. |
| `settings_dashboard.py` | Theme selection, font size, paths, execution device (CPU/CUDA/Mixed Precision), random seed, and autosave. |

---

## 4. Verification & Testing Summary

The test suite in `tests/test_dashboard.py` achieves **100% pass rate (67/67 passed)** in headless Qt mode.

### Execution Command
```bash
python -m pytest tests/test_dashboard.py -v
```

```
============================= 67 passed in 4.84s ==============================
```
