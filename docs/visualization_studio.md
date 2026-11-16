# Advanced Visualization Studio & Explainable AI Dashboard

## 1. Architectural Overview

The **Advanced Visualization Studio & Explainable AI Dashboard** (`app/visualization/`) provides a complete offline visualization engine for **Aegis Quantum AI**. It enables deep inspection of training dynamics, evaluation metrics, hardware benchmarks, multi-experiment comparisons, XAI attributions (SHAP, Integrated Gradients, Grad-CAM), Transformer self-attention heads, quantum feature distributions, variational quantum circuits, 2D/3D latent embeddings (PCA, t-SNE, UMAP), and publication-ready IEEE figures (PNG, SVG, PDF, EPS, TeX).

```
+-----------------------------------------------------------------------------------+
|               Advanced Visualization Studio & Explainable AI Dashboard            |
|                            (app/visualization/ Package)                           |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  * VisualizationManager     --> Central controller for all visualization modules  |
|  * ChartManager             --> Embedded Matplotlib & PyQtGraph interactive canvas  |
|  * ExportManager            --> Multi-format exporter (PNG/SVG/PDF/EPS/CSV/TeX)   |
|  * RealtimePlots            --> Streaming 1Hz live telemetry and loss curves      |
|  * TrainingVisualizer       --> Loss, accuracy, F1, learning rate, gradient norms  |
|  * EvaluationVisualizer     --> Confusion matrix heatmaps, ROC/PR curves, ECE       |
|  * BenchmarkVisualizer      --> Throughput, latency, VRAM, and quantum radar charts |
|  * ExperimentVisualizer     --> Multi-run comparisons, timelines, rankings        |
|  * AttentionVisualizer      --> Transformer attention heatmaps and rollout        |
|  * FeatureImportance        --> Permutation importance, ranking, and top-K bars    |
|  * SHAPVisualizerStudio     --> Offline SHAP Waterfall, Force, and Beeswarm plots   |
|  * IntegratedGradients      --> Gradient x Input, SmoothGrad, and Saliency maps     |
|  * GradCAMVisualizer        --> Activation heatmaps and tensor overlays           |
|  * QuantumVisualizer        --> Pauli expectation values and measurement stats      |
|  * CircuitVisualizer        --> Variational quantum circuit (VQC) 2D diagrams       |
|  * DimensionalityReducer    --> PCA, t-SNE, and UMAP latent feature projection      |
|  * EmbeddingVisualizer      --> Interactive 2D & 3D latent scatter plots           |
|  * PublicationFigures       --> IEEE manuscript high-res 300+ DPI figure generator |
|  * VisualizationUtils       --> Catppuccin/IEEE palettes and DPI context manager   |
|                                                                                   |
+-----------------------------------------------------------------------------------+
```

---

## 2. Architecture & Design Patterns

### Component Diagram

```plantuml
@startuml
package "app.visualization" {
    [VisualizationManager] --> [ChartManager]
    [VisualizationManager] --> [ExportManager]
    [VisualizationManager] --> [RealtimePlots]
    [VisualizationManager] --> [TrainingVisualizer]
    [VisualizationManager] --> [EvaluationVisualizer]
    [VisualizationManager] --> [BenchmarkVisualizer]
    [VisualizationManager] --> [ExperimentVisualizer]
    [VisualizationManager] --> [AttentionVisualizer]
    [VisualizationManager] --> [FeatureImportanceVisualizer]
    [VisualizationManager] --> [SHAPVisualizerStudio]
    [VisualizationManager] --> [IntegratedGradientsVisualizer]
    [VisualizationManager] --> [GradCAMVisualizer]
    [VisualizationManager] --> [QuantumVisualizer]
    [VisualizationManager] --> [CircuitVisualizer]
    [VisualizationManager] --> [EmbeddingVisualizer]
    [VisualizationManager] --> [PublicationFigures]

    [EmbeddingVisualizer] --> [DimensionalityReducer]
    [PublicationFigures] --> [ExportManager]
}

package "PySide6 MLOps Dashboard" {
    [Offline MLOps Dashboard]
}

[VisualizationManager] --> [Offline MLOps Dashboard]
@fontname "Consolas"
@enduml
```

---

## 3. Module Specifications

| Module File | Key Class / Functions | Description |
| :--- | :--- | :--- |
| `visualization_utils.py` | `VisualizationUtils`, `VisualizationConfig`, `AEGIS_PALETTES` | Color palettes (Catppuccin, IEEE, Vibrant), high-DPI (300+ DPI) setup, and JSON serialization. |
| `export_manager.py` | `ExportManager` | Multi-format exporter for PNG, SVG, PDF, EPS, CSV, JSON, and LaTeX tables. |
| `chart_manager.py` | `ChartManager` | Canvas registry and interactive figure lifecycle manager. |
| `realtime_plots.py` | `RealtimePlots` | Real-time streaming 1Hz live training curves and telemetry graphs. |
| `training_visualizer.py` | `TrainingVisualizer` | Loss curves, accuracy, F1 score, learning rate decay, and gradient norms. |
| `evaluation_visualizer.py` | `EvaluationVisualizer` | Confusion matrix heatmaps, ROC curves, PR curves, and calibration plots. |
| `benchmark_visualizer.py` | `BenchmarkVisualizer` | Throughput bar charts, latency comparisons, and quantum resource radar charts. |
| `experiment_visualizer.py` | `ExperimentVisualizer` | Multi-experiment performance comparisons and ranking bars. |
| `attention_visualizer.py` | `AttentionVisualizer` | Transformer multi-head self-attention heatmaps and rollout. |
| `feature_importance.py` | `FeatureImportanceVisualizer` | Permutation feature importance, top-K bars, and ranking tables. |
| `shap_visualizer.py` | `SHAPVisualizerStudio` | Offline SHAP summary bar, waterfall, and force plots. |
| `integrated_gradients.py` | `IntegratedGradientsVisualizer` | Integrated Gradients, SmoothGrad, and Saliency maps. |
| `gradcam_visualizer.py` | `GradCAMVisualizer` | Grad-CAM activation heatmaps and feature map overlays. |
| `quantum_visualizer.py` | `QuantumVisualizer` | Quantum Pauli expectation values `<Z_i>` and qubit contribution rankings. |
| `circuit_visualizer.py` | `CircuitVisualizer` | Variational Quantum Circuit (VQC) 2D wire diagrams with rotation gates & CNOTs. |
| `dimensionality_reduction.py` | `DimensionalityReducer` | Latent feature space projection using PCA and t-SNE. |
| `embedding_visualizer.py` | `EmbeddingVisualizer` | Interactive 2D and 3D scatter plots of projected feature embeddings. |
| `report_figures.py` | `PublicationFigures` | IEEE publication-grade high-resolution manuscript figure generator. |
| `visualization_manager.py` | `VisualizationManager` | Top-level controller orchestrating all visualization modules and PySide6 Dashboard sync. |

---

## 4. Verification & Testing Summary

The test suite in `tests/test_visualization.py` achieves **100% pass rate (75/75 passed)**.

### Execution Command
```bash
python -m pytest tests/test_visualization.py -v
```

```
====================== 75 passed, 4 warnings in 14.31s =======================
```
