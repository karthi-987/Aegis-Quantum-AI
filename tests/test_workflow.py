"""
Comprehensive PyTest Suite for Aegis Quantum AI Workflow Automation (Task 7.5).

Tests WorkflowState, Context, EventBus, Logger, Utils, Validator, Monitor, Executor,
Builder, Templates, Orchestrator, Scheduler, and WorkflowManager.
"""

import json
import os
import tempfile
import threading
import time
import pytest
import numpy as np
import torch
import pandas as pd

from app.workflow.workflow_state import WorkflowState, StageState, WorkflowStatus
from app.workflow.workflow_context import WorkflowContext
from app.workflow.workflow_events import WorkflowEventBus, WorkflowEvent, WorkflowEventType
from app.workflow.workflow_logger import WorkflowLogger
from app.workflow.workflow_utils import WorkflowUtils
from app.workflow.workflow_validator import WorkflowValidator
from app.workflow.workflow_monitor import WorkflowMonitor
from app.workflow.workflow_executor import WorkflowExecutor
from app.workflow.pipeline_orchestrator import PipelineOrchestrator
from app.workflow.workflow_builder import WorkflowBuilder
from app.workflow.workflow_templates import WorkflowTemplates
from app.workflow.workflow_scheduler import WorkflowScheduler
from app.workflow.workflow_manager import WorkflowManager


# =====================================================================
# 1. WorkflowState & StageState Tests (6 tests)
# =====================================================================

def test_stage_state_creation():
    st = StageState(name="training")
    assert st.name == "training"
    assert st.status == WorkflowStatus.PENDING
    assert st.retry_count == 0

def test_stage_state_to_from_dict():
    st = StageState(name="dataset_loading", status=WorkflowStatus.RUNNING, duration=2.5)
    d = st.to_dict()
    assert d["name"] == "dataset_loading"
    assert d["status"] == "RUNNING"
    st2 = StageState.from_dict(d)
    assert st2.status == WorkflowStatus.RUNNING
    assert st2.duration == 2.5

def test_workflow_state_creation():
    wf = WorkflowState(workflow_id="WF-001", name="Test_Pipeline")
    assert wf.workflow_id == "WF-001"
    assert wf.status == WorkflowStatus.PENDING
    assert wf.progress_percentage == 0.0

def test_workflow_state_update_progress():
    wf = WorkflowState(
        workflow_id="WF-002",
        name="Test",
        stages={
            "st1": StageState(name="st1", status=WorkflowStatus.COMPLETED),
            "st2": StageState(name="st2", status=WorkflowStatus.RUNNING),
            "st3": StageState(name="st3", status=WorkflowStatus.PENDING),
        },
    )
    prog = wf.update_progress()
    assert abs(prog - 33.333) < 0.1

def test_workflow_state_to_from_dict():
    wf = WorkflowState(workflow_id="WF-003", name="Test_Dict", status=WorkflowStatus.COMPLETED)
    d = wf.to_dict()
    assert d["workflow_id"] == "WF-003"
    assert d["status"] == "COMPLETED"
    wf2 = WorkflowState.from_dict(d)
    assert wf2.status == WorkflowStatus.COMPLETED

def test_workflow_state_json_persistence(tmp_path):
    path = str(tmp_path / "state.json")
    wf = WorkflowState(workflow_id="WF-004", name="JSON_Test")
    wf.save_to_json(path)
    assert os.path.exists(path)
    wf2 = WorkflowState.load_from_json(path)
    assert wf2.workflow_id == "WF-004"


# =====================================================================
# 2. WorkflowContext Tests (7 tests)
# =====================================================================

def test_workflow_context_creation():
    ctx = WorkflowContext(config={"epochs": 5})
    assert ctx.config["epochs"] == 5
    assert ctx.dataset is None

def test_workflow_context_set_get():
    ctx = WorkflowContext()
    ctx.set("key1", "val1")
    assert ctx.get("key1") == "val1"
    assert ctx.get("key2", "default") == "default"

def test_workflow_context_has_delete():
    ctx = WorkflowContext()
    ctx.set("k1", 100)
    assert ctx.has("k1") is True
    assert ctx.delete("k1") is True
    assert ctx.has("k1") is False

def test_workflow_context_clear():
    ctx = WorkflowContext()
    ctx.set("k1", 1)
    ctx.reports["r1"] = "path1"
    ctx.clear()
    assert ctx.get("k1") is None
    assert len(ctx.reports) == 0

def test_workflow_context_artifacts():
    ctx = WorkflowContext()
    ctx.reports["ieee"] = "report.md"
    ctx.export_paths["pt"] = "model.pt"
    assert ctx.reports["ieee"] == "report.md"
    assert ctx.export_paths["pt"] == "model.pt"

def test_workflow_context_to_dict():
    ctx = WorkflowContext()
    d = ctx.to_dict()
    assert d["has_dataset"] is False
    assert d["has_model"] is False

def test_workflow_context_thread_safety():
    ctx = WorkflowContext()
    def worker():
        for i in range(50):
            ctx.set(f"key_{i}", i)
    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert ctx.has("key_49")


# =====================================================================
# 3. WorkflowEventBus Tests (6 tests)
# =====================================================================

def test_event_bus_creation():
    bus = WorkflowEventBus()
    assert len(bus._listeners) == 0

def test_event_bus_subscribe_publish():
    bus = WorkflowEventBus()
    received = []
    bus.subscribe(WorkflowEventType.STAGE_STARTED, lambda e: received.append(e))
    evt = WorkflowEvent(event_type=WorkflowEventType.STAGE_STARTED, workflow_id="WF-1", stage_name="st1")
    bus.publish(evt)
    assert len(received) == 1
    assert received[0].stage_name == "st1"

def test_event_bus_global_subscribe():
    bus = WorkflowEventBus()
    received = []
    bus.subscribe_all(lambda e: received.append(e))
    bus.publish(WorkflowEvent(event_type=WorkflowEventType.WORKFLOW_STARTED, workflow_id="WF-1"))
    bus.publish(WorkflowEvent(event_type=WorkflowEventType.WORKFLOW_COMPLETED, workflow_id="WF-1"))
    assert len(received) == 2

def test_event_bus_unsubscribe():
    bus = WorkflowEventBus()
    received = []
    cb = lambda e: received.append(e)
    bus.subscribe_all(cb)
    bus.publish(WorkflowEvent(event_type=WorkflowEventType.WORKFLOW_STARTED, workflow_id="WF-1"))
    bus.unsubscribe(cb)
    bus.publish(WorkflowEvent(event_type=WorkflowEventType.WORKFLOW_COMPLETED, workflow_id="WF-1"))
    assert len(received) == 1

def test_event_bus_custom_events():
    bus = WorkflowEventBus()
    received = []
    bus.subscribe(WorkflowEventType.CUSTOM, lambda e: received.append(e))
    bus.publish(WorkflowEvent(event_type=WorkflowEventType.CUSTOM, workflow_id="WF-1", payload={"msg": "hello"}))
    assert len(received) == 1
    assert received[0].payload["msg"] == "hello"

def test_event_bus_string_type_subscribe():
    bus = WorkflowEventBus()
    received = []
    bus.subscribe("STAGE_FINISHED", lambda e: received.append(e))
    bus.publish(WorkflowEvent(event_type=WorkflowEventType.STAGE_FINISHED, workflow_id="WF-1"))
    assert len(received) == 1


# =====================================================================
# 4. WorkflowLogger Tests (5 tests)
# =====================================================================

def test_logger_creation():
    logger = WorkflowLogger("WF-LOG")
    assert logger.workflow_id == "WF-LOG"

def test_logger_log_levels():
    logger = WorkflowLogger("WF-LOG")
    logger.info("info msg")
    logger.warning("warn msg")
    logger.error("err msg")
    assert len(logger.entries) == 3

def test_logger_export_json(tmp_path):
    logger = WorkflowLogger("WF-LOG", log_dir=str(tmp_path))
    logger.info("json msg")
    path = logger.export_json()
    assert os.path.exists(path)

def test_logger_export_csv(tmp_path):
    logger = WorkflowLogger("WF-LOG", log_dir=str(tmp_path))
    logger.info("csv msg")
    path = logger.export_csv()
    assert os.path.exists(path)

def test_logger_export_markdown(tmp_path):
    logger = WorkflowLogger("WF-LOG", log_dir=str(tmp_path))
    logger.info("md msg")
    path = logger.export_markdown()
    assert os.path.exists(path)


# =====================================================================
# 5. WorkflowUtils Tests (5 tests)
# =====================================================================

def test_utils_retry_with_backoff_success():
    calls = []
    def fn():
        calls.append(1)
        return "success"
    ok, res, exc = WorkflowUtils.retry_with_backoff(fn, max_retries=3)
    assert ok is True
    assert res == "success"
    assert len(calls) == 1

def test_utils_retry_with_backoff_failure():
    def fn():
        raise ValueError("error")
    ok, res, exc = WorkflowUtils.retry_with_backoff(fn, max_retries=2, initial_delay=0.01)
    assert ok is False
    assert isinstance(exc, ValueError)

def test_utils_topological_sort_dag_valid():
    stages = {
        "A": [],
        "B": ["A"],
        "C": ["B"],
    }
    sorted_nodes, cycle = WorkflowUtils.topological_sort_dag(stages)
    assert cycle is False
    assert sorted_nodes == ["A", "B", "C"]

def test_utils_topological_sort_dag_cycle():
    stages = {
        "A": ["B"],
        "B": ["A"],
    }
    sorted_nodes, cycle = WorkflowUtils.topological_sort_dag(stages)
    assert cycle is True

def test_utils_calculate_eta():
    eta = WorkflowUtils.calculate_eta(completed=2, total=10, elapsed_seconds=10.0)
    assert eta == 40.0


# =====================================================================
# 6. WorkflowValidator Tests (5 tests)
# =====================================================================

def test_validator_config_valid():
    ok, errs = WorkflowValidator.validate_workflow_config({"output_dir": "results", "device": "cpu"})
    assert ok is True
    assert len(errs) == 0

def test_validator_config_invalid_cuda():
    if not torch.cuda.is_available():
        ok, errs = WorkflowValidator.validate_workflow_config({"device": "cuda"})
        assert ok is False
        assert any("CUDA" in e for e in errs)

def test_validator_config_nonexistent_dataset():
    ok, errs = WorkflowValidator.validate_workflow_config({"dataset_path": "nonexistent.csv"})
    assert ok is False

def test_validator_dag_valid():
    ok, errs = WorkflowValidator.validate_stage_dag({"st1": [], "st2": ["st1"]})
    assert ok is True

def test_validator_dag_missing_dep():
    ok, errs = WorkflowValidator.validate_stage_dag({"st1": ["unknown_dep"]})
    assert ok is False
    assert any("unknown" in e for e in errs)


# =====================================================================
# 7. WorkflowMonitor Tests (5 tests)
# =====================================================================

def test_monitor_creation():
    mon = WorkflowMonitor()
    assert mon.current_stage is None

def test_monitor_workflow_lifecycle():
    bus = WorkflowEventBus()
    mon = WorkflowMonitor(event_bus=bus)
    wf = WorkflowState(workflow_id="WF-MON", name="Mon_Test")
    mon.start_workflow_monitoring(wf)
    assert wf.status == WorkflowStatus.RUNNING

def test_monitor_stage_lifecycle():
    mon = WorkflowMonitor()
    wf = WorkflowState(workflow_id="WF-MON", name="Mon_Test", stages={"st1": StageState(name="st1")})
    mon.start_stage_monitoring(wf, "st1")
    assert wf.current_stage == "st1"
    dur = mon.finish_stage_monitoring(wf, "st1", output_summary={"result": "ok"})
    assert dur >= 0.0
    assert wf.stages["st1"].status == WorkflowStatus.COMPLETED

def test_monitor_finish_workflow():
    mon = WorkflowMonitor()
    wf = WorkflowState(workflow_id="WF-MON", name="Mon_Test")
    mon.finish_workflow_monitoring(wf, success=True)
    assert wf.status == WorkflowStatus.COMPLETED

def test_monitor_telemetry():
    mon = WorkflowMonitor()
    telem = mon.get_resource_telemetry()
    assert "cpu_percent" in telem
    assert "ram_percent" in telem


# =====================================================================
# 8. WorkflowExecutor Tests (4 tests)
# =====================================================================

def test_executor_success():
    exec_unit = WorkflowExecutor()
    ctx = WorkflowContext()
    st = StageState(name="test_stage")
    handler = lambda c: {"output": "ok"}
    ok, out, err = exec_unit.execute_stage("test_stage", handler, ctx, st)
    assert ok is True
    assert out["output"] == "ok"
    assert st.status == WorkflowStatus.COMPLETED

def test_executor_failure():
    exec_unit = WorkflowExecutor()
    ctx = WorkflowContext()
    st = StageState(name="fail_stage", max_retries=1)
    def fail_handler(c):
        raise ValueError("Handler error")
    ok, out, err = exec_unit.execute_stage("fail_stage", fail_handler, ctx, st)
    assert ok is False
    assert "Handler error" in err
    assert st.status == WorkflowStatus.FAILED

def test_executor_context_mutation():
    exec_unit = WorkflowExecutor()
    ctx = WorkflowContext()
    st = StageState(name="mut_stage")
    def mut_handler(c):
        c.set("shared", 42)
        return {"done": True}
    exec_unit.execute_stage("mut_stage", mut_handler, ctx, st)
    assert ctx.get("shared") == 42

def test_executor_retry_count():
    exec_unit = WorkflowExecutor()
    ctx = WorkflowContext()
    st = StageState(name="retry_stage", max_retries=2)
    attempts = [0]
    def retry_handler(c):
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("First attempt fail")
        return {"status": "recovered"}
    ok, out, err = exec_unit.execute_stage("retry_stage", retry_handler, ctx, st)
    assert ok is True
    assert out["status"] == "recovered"


# =====================================================================
# 9. WorkflowBuilder Tests (5 tests)
# =====================================================================

def test_builder_creation():
    b = WorkflowBuilder("Custom_WF")
    assert b.name == "Custom_WF"

def test_builder_fluid_api():
    b = WorkflowBuilder("Fluid_WF")
    wf = b.set_config("epochs", 10).add_stage("st1").add_stage("st2", dependencies=["st1"]).build()
    assert wf.name == "Fluid_WF"
    assert len(wf.stages) == 2

def test_builder_invalid_dag_cycle():
    b = WorkflowBuilder("Cycle_WF")
    b.add_stage("A", dependencies=["B"]).add_stage("B", dependencies=["A"])
    with pytest.raises(ValueError) as exc:
        b.build()
    assert "Invalid workflow" in str(exc.value)

def test_builder_config_setting():
    b = WorkflowBuilder()
    b.set_config("device", "cpu")
    wf = b.add_stage("st1").build()
    assert wf.metadata["config"]["device"] == "cpu"

def test_builder_stage_max_retries():
    b = WorkflowBuilder()
    wf = b.add_stage("st1", max_retries=5).build()
    assert wf.stages["st1"].max_retries == 5


# =====================================================================
# 10. WorkflowTemplates Tests (7 tests)
# =====================================================================

def test_template_training_only():
    wf = WorkflowTemplates.training_only()
    assert "dataset_loading" in wf.stages
    assert "training" in wf.stages

def test_template_inference_only():
    wf = WorkflowTemplates.inference_only()
    assert "evaluation" in wf.stages

def test_template_evaluation_only():
    wf = WorkflowTemplates.evaluation_only()
    assert "evaluation" in wf.stages

def test_template_benchmark_pipeline():
    wf = WorkflowTemplates.benchmark_pipeline()
    assert "benchmark" in wf.stages

def test_template_research_pipeline():
    wf = WorkflowTemplates.research_pipeline()
    assert "experiment_tracking" in wf.stages

def test_template_publication_pipeline():
    wf = WorkflowTemplates.publication_pipeline()
    assert "ieee_report_generation" in wf.stages

def test_template_full_end_to_end_pipeline():
    wf = WorkflowTemplates.full_end_to_end_pipeline()
    assert len(wf.stages) == 12


# =====================================================================
# 11. PipelineOrchestrator Tests (8 tests)
# =====================================================================

def test_orchestrator_creation():
    orch = PipelineOrchestrator()
    assert len(orch.STAGES_ORDER) == 12

def test_orchestrator_stage_dataset_loading():
    orch = PipelineOrchestrator()
    ctx = WorkflowContext(config={})
    res = orch._stage_dataset_loading(ctx)
    assert res["samples"] == 200
    assert ctx.dataset is not None

def test_orchestrator_stage_preprocessing():
    orch = PipelineOrchestrator()
    ctx = WorkflowContext(config={})
    orch._stage_dataset_loading(ctx)
    res = orch._stage_preprocessing(ctx)
    assert res["train_samples"] == 150
    assert ctx.processed_data is not None

def test_orchestrator_stage_model_initialization():
    orch = PipelineOrchestrator()
    ctx = WorkflowContext(config={"input_dim": 30, "n_qubits": 4})
    res = orch._stage_model_initialization(ctx)
    assert res["n_qubits"] == 4
    assert ctx.model is not None

def test_orchestrator_stage_training():
    orch = PipelineOrchestrator()
    ctx = WorkflowContext(config={"epochs": 1})
    orch._stage_dataset_loading(ctx)
    orch._stage_preprocessing(ctx)
    orch._stage_model_initialization(ctx)
    res = orch._stage_training(ctx)
    assert "best_val_loss" in res

def test_orchestrator_stage_evaluation():
    orch = PipelineOrchestrator()
    ctx = WorkflowContext(config={"epochs": 1})
    orch._stage_dataset_loading(ctx)
    orch._stage_preprocessing(ctx)
    orch._stage_model_initialization(ctx)
    res = orch._stage_evaluation(ctx)
    assert "accuracy" in res

def test_orchestrator_stage_export(tmp_path):
    orch = PipelineOrchestrator()
    ctx = WorkflowContext(config={"output_dir": str(tmp_path)})
    orch._stage_model_initialization(ctx)
    res = orch._stage_model_export(ctx)
    assert os.path.exists(res["exported_path"])

def test_orchestrator_full_pipeline_run(tmp_path):
    orch = PipelineOrchestrator()
    ctx = WorkflowContext(config={"epochs": 1, "output_dir": str(tmp_path)})
    wf = WorkflowTemplates.full_end_to_end_pipeline()
    ok = orch.execute_pipeline(ctx, wf)
    assert ok is True
    assert wf.status == WorkflowStatus.COMPLETED


# =====================================================================
# 12. WorkflowScheduler Tests (5 tests)
# =====================================================================

def test_scheduler_creation():
    sched = WorkflowScheduler()
    assert sched.get_queue_length() == 0

def test_scheduler_submit_job():
    sched = WorkflowScheduler()
    wf = WorkflowTemplates.training_only()
    job_id = sched.submit_job(wf, priority=1)
    assert job_id == wf.workflow_id
    assert sched.get_queue_length() == 1

def test_scheduler_worker_execution():
    sched = WorkflowScheduler()
    sched.start()
    wf = WorkflowTemplates.benchmark_pipeline()
    sched.submit_job(wf, priority=1)
    time.sleep(0.5)
    sched.stop()
    assert wf.status == WorkflowStatus.COMPLETED

def test_scheduler_priority_ordering():
    sched = WorkflowScheduler()
    wf1 = WorkflowTemplates.benchmark_pipeline()
    wf2 = WorkflowTemplates.benchmark_pipeline()
    sched.submit_job(wf1, priority=10)
    sched.submit_job(wf2, priority=1)
    assert sched._job_queue[0].workflow_state.workflow_id == wf2.workflow_id

def test_scheduler_stop():
    sched = WorkflowScheduler()
    sched.start()
    assert sched._is_running is True
    sched.stop()
    assert sched._is_running is False


# =====================================================================
# 13. WorkflowManager Tests (10 tests)
# =====================================================================

def test_manager_creation(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    assert len(mgr.list_workflows()) == 0
    mgr.shutdown()

def test_manager_create_workflow(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Test_WF", template="full_end_to_end")
    assert wf.name == "Test_WF"
    assert len(mgr.list_workflows()) == 1
    mgr.shutdown()

def test_manager_save_load_workflow(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Save_WF")
    path = mgr.save_workflow(wf.workflow_id)
    assert os.path.exists(path)

    mgr.delete_workflow(wf.workflow_id)
    assert len(mgr.list_workflows()) == 0

    wf2 = mgr.load_workflow(path)
    assert wf2.name == "Save_WF"
    mgr.shutdown()

def test_manager_duplicate_workflow(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Orig_WF")
    dup = mgr.duplicate_workflow(wf.workflow_id, new_name="Dup_WF")
    assert dup.name == "Dup_WF"
    assert dup.workflow_id != wf.workflow_id
    assert len(mgr.list_workflows()) == 2
    mgr.shutdown()

def test_manager_execute_sync(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Exec_WF", template="benchmark", config={"epochs": 1})
    ok = mgr.execute_workflow(wf.workflow_id)
    assert ok is True
    assert wf.status == WorkflowStatus.COMPLETED
    mgr.shutdown()

def test_manager_execute_async(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Async_WF", template="benchmark", config={"epochs": 1})
    ok = mgr.execute_workflow(wf.workflow_id, async_mode=True)
    assert ok is True
    time.sleep(0.5)
    assert wf.status in (WorkflowStatus.RUNNING, WorkflowStatus.COMPLETED)
    mgr.shutdown()

def test_manager_pause_resume_stop(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Pause_WF")
    mgr.pause_workflow(wf.workflow_id)
    assert wf.status == WorkflowStatus.PAUSED
    mgr.resume_workflow(wf.workflow_id)
    assert wf.status == WorkflowStatus.RUNNING
    mgr.stop_workflow(wf.workflow_id)
    assert wf.status == WorkflowStatus.CANCELLED
    mgr.shutdown()

def test_manager_restart_workflow(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Restart_WF", template="benchmark")
    mgr.execute_workflow(wf.workflow_id)
    assert wf.status == WorkflowStatus.COMPLETED
    ok = mgr.restart_workflow(wf.workflow_id)
    assert ok is True
    mgr.shutdown()

def test_manager_queue_workflow(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Queue_WF")
    job_id = mgr.queue_workflow(wf.workflow_id, priority=2)
    assert job_id == wf.workflow_id
    mgr.shutdown()

def test_manager_get_workflow(tmp_path):
    mgr = WorkflowManager(storage_dir=str(tmp_path))
    wf = mgr.create_workflow("Get_WF")
    fetched = mgr.get_workflow(wf.workflow_id)
    assert fetched is not None
    assert fetched.name == "Get_WF"
    mgr.shutdown()
