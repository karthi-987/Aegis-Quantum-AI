# Unified Workflow Automation & AI Pipeline Orchestrator

## 1. Architectural Overview

The **Unified Workflow Automation Engine** (`app/workflow/`) connects every subsystem of **Aegis Quantum AI** into an automated, single-button execution pipeline. It orchestrates the complete 12-stage AI lifecycle locally without cloud dependencies.

```
+-----------------------------------------------------------------------------------+
|                        Unified Workflow Automation Engine                         |
|                             (app/workflow/ Package)                               |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  1. Dataset Loading         --> Loads synthetic/local CSV traffic dataset         |
|  2. Data Validation         --> Checks schemas, missing values, duplicates        |
|  3. Preprocessing           --> Normalizes features, generates train/val splits   |
|  4. Model Initialization    --> Instantiates 8-stage AegisQuantumAI model          |
|  5. Training                --> Executes AegisTrainer multi-epoch fitting         |
|  6. Optimization            --> Performs quantization/pruning optimization       |
|  7. Evaluation              --> Calculates 15+ metrics via AegisEvaluator        |
|  8. Benchmark               --> Profiles latency, throughput, VRAM, and Q-depth   |
|  9. Experiment Tracking     --> Records experiment run into ExperimentManager     |
| 10. IEEE Report Generation   --> Generates publication LaTeX/Markdown draft       |
| 11. Model Export            --> Exports PyTorch .pt, ONNX, or TorchScript          |
| 12. Deployment              --> Emits local desktop deployment manifest           |
|                                                                                   |
+-----------------------------------------------------------------------------------+
|  Subsystems: PySide6 Dashboard | EventBus | Thread Pool Scheduler | System Monitor |
+-----------------------------------------------------------------------------------+
```

---

## 2. Architecture & Design Patterns

### Component Diagram

```plantuml
@startuml
package "app.workflow" {
    [WorkflowManager] --> [PipelineOrchestrator]
    [WorkflowManager] --> [WorkflowScheduler]
    [WorkflowManager] --> [WorkflowEventBus]
    [WorkflowManager] --> [WorkflowMonitor]
    [WorkflowManager] --> [WorkflowLogger]

    [PipelineOrchestrator] --> [WorkflowExecutor]
    [WorkflowExecutor] --> [WorkflowContext]
    [WorkflowExecutor] --> [WorkflowState]

    [WorkflowBuilder] --> [WorkflowState]
    [WorkflowTemplates] --> [WorkflowState]
}

package "Subsystems" {
    [Dataset Pipeline]
    [AegisQuantumAI]
    [AegisTrainer]
    [AegisEvaluator]
    [BenchmarkRunner]
    [AegisExperimentManager]
    [PublicationToolkit]
    [Desktop Dashboard]
}

[PipelineOrchestrator] --> [Dataset Pipeline]
[PipelineOrchestrator] --> [AegisQuantumAI]
[PipelineOrchestrator] --> [AegisTrainer]
[PipelineOrchestrator] --> [AegisEvaluator]
[PipelineOrchestrator] --> [BenchmarkRunner]
[PipelineOrchestrator] --> [AegisExperimentManager]
[PipelineOrchestrator] --> [PublicationToolkit]
[WorkflowEventBus] --> [Desktop Dashboard]
@fontname "Consolas"
@enduml
```

---

## 3. Module Specifications

| Module File | Class / Function | Description |
| :--- | :--- | :--- |
| `workflow_state.py` | `WorkflowStatus`, `StageState`, `WorkflowState` | Dataclasses for workflow state, stage timers, errors, and JSON serialization. |
| `workflow_context.py` | `WorkflowContext` | Thread-safe shared memory container passing artifacts across pipeline stages. |
| `workflow_events.py` | `WorkflowEventType`, `WorkflowEvent`, `WorkflowEventBus` | Pub/sub event engine for progress signals and dashboard updates. |
| `workflow_logger.py` | `WorkflowLogger` | Structured logger emitting JSON, CSV, and Markdown execution summaries. |
| `workflow_utils.py` | `WorkflowUtils` | Retries with exponential backoff, DAG topological sorting, and ETA math. |
| `workflow_validator.py` | `WorkflowValidator` | Pre-flight validation of datasets, configs, CUDA/CPU, and DAG cycle detection. |
| `workflow_monitor.py` | `WorkflowMonitor` | Live CPU/RAM/GPU telemetry monitoring, stage duration tracking, and signals. |
| `workflow_executor.py` | `WorkflowExecutor` | Stage execution unit with retries, error handling, and timing. |
| `pipeline_orchestrator.py` | `PipelineOrchestrator` | Automated 12-stage pipeline runner (Dataset -> Preprocess -> Model -> Train -> Eval -> Benchmark -> Exp -> Report -> Export -> Deploy). |
| `workflow_builder.py` | `WorkflowBuilder` | Fluent builder API for assembling custom workflows. |
| `workflow_templates.py` | `WorkflowTemplates` | Ready-made templates (`training_only`, `inference_only`, `research_pipeline`, `publication_pipeline`, `full_end_to_end`). |
| `workflow_scheduler.py` | `WorkflowScheduler` | Priority execution queue and background worker thread pool. |
| `workflow_manager.py` | `WorkflowManager` | Top-level control engine for creating, executing, pausing, cancelling, and saving workflows. |

---

## 4. Verification & Testing Summary

The test suite in `tests/test_workflow.py` achieves **100% pass rate (78/78 passed)**.

### Execution Command
```bash
python -m pytest tests/test_workflow.py -v
```

```
====================== 78 passed, 10 warnings in 42.77s =======================
```
