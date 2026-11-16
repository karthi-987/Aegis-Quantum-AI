"""
Aegis Quantum AI — Unified Workflow Automation & AI Pipeline Orchestrator Package (Task 7.5).

Provides single-button automation for the complete AI lifecycle:
Dataset -> Preprocessing -> Model Init -> Training -> Optimization -> Evaluation -> Benchmark -> Experiment Tracking -> IEEE Report -> Export -> Deployment.
"""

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

__all__ = [
    "WorkflowState",
    "StageState",
    "WorkflowStatus",
    "WorkflowContext",
    "WorkflowEventBus",
    "WorkflowEvent",
    "WorkflowEventType",
    "WorkflowLogger",
    "WorkflowUtils",
    "WorkflowValidator",
    "WorkflowMonitor",
    "WorkflowExecutor",
    "PipelineOrchestrator",
    "WorkflowBuilder",
    "WorkflowTemplates",
    "WorkflowScheduler",
    "WorkflowManager",
]
