"""
Workflow Manager Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowManager top-level orchestrator for workflow lifecycle, execution, queuing, and dashboard integration.
"""

from typing import Dict, Any, List, Optional
import os
import threading
import uuid

from app.workflow.workflow_state import WorkflowState, WorkflowStatus, StageState
from app.workflow.workflow_context import WorkflowContext
from app.workflow.workflow_events import WorkflowEventBus, WorkflowEvent, WorkflowEventType
from app.workflow.workflow_logger import WorkflowLogger
from app.workflow.workflow_monitor import WorkflowMonitor
from app.workflow.workflow_validator import WorkflowValidator
from app.workflow.workflow_builder import WorkflowBuilder
from app.workflow.workflow_templates import WorkflowTemplates
from app.workflow.pipeline_orchestrator import PipelineOrchestrator
from app.workflow.workflow_scheduler import WorkflowScheduler


class WorkflowManager:
    """
    Top-Level Workflow Lifecycle Manager and Subsystem Automation Control Center.
    """

    def __init__(self, storage_dir: str = "results/workflows"):
        self.storage_dir = storage_dir
        self._lock = threading.RLock()

        self.event_bus = WorkflowEventBus()
        self.monitor = WorkflowMonitor(event_bus=self.event_bus)
        self.orchestrator = PipelineOrchestrator(event_bus=self.event_bus)
        self.scheduler = WorkflowScheduler(event_bus=self.event_bus)

        self._workflows: Dict[str, WorkflowState] = {}
        self._contexts: Dict[str, WorkflowContext] = {}
        self._loggers: Dict[str, WorkflowLogger] = {}

        os.makedirs(self.storage_dir, exist_ok=True)
        self.scheduler.start()

    def create_workflow(
        self,
        name: str = "Automated_Pipeline",
        template: str = "full_end_to_end",
        config: Optional[Dict[str, Any]] = None,
    ) -> WorkflowState:
        """
        Creates and registers a new workflow state object from template or builder.

        Parameters
        ----------
        name : str
        template : str
        config : Optional[Dict[str, Any]]

        Returns
        -------
        WorkflowState
        """
        cfg = config or {}
        tmpl = template.lower()

        if tmpl == "training_only":
            wf_state = WorkflowTemplates.training_only(name=name, config=cfg)
        elif tmpl == "inference_only" or tmpl == "evaluation_only":
            wf_state = WorkflowTemplates.inference_only(name=name, config=cfg)
        elif tmpl == "benchmark":
            wf_state = WorkflowTemplates.benchmark_pipeline(name=name, config=cfg)
        elif tmpl == "research":
            wf_state = WorkflowTemplates.research_pipeline(name=name, config=cfg)
        elif tmpl == "publication":
            wf_state = WorkflowTemplates.publication_pipeline(name=name, config=cfg)
        else:
            wf_state = WorkflowTemplates.full_end_to_end_pipeline(name=name, config=cfg)

        with self._lock:
            self._workflows[wf_state.workflow_id] = wf_state
            self._contexts[wf_state.workflow_id] = WorkflowContext(config=wf_state.metadata.get("config", {}))
            self._contexts[wf_state.workflow_id].set("workflow_id", wf_state.workflow_id)
            self._loggers[wf_state.workflow_id] = WorkflowLogger(workflow_id=wf_state.workflow_id)

        return wf_state

    def load_workflow(self, file_path: str) -> WorkflowState:
        """Loads workflow state from JSON file and registers it."""
        wf_state = WorkflowState.load_from_json(file_path)
        with self._lock:
            self._workflows[wf_state.workflow_id] = wf_state
            self._contexts[wf_state.workflow_id] = WorkflowContext(config=wf_state.metadata.get("config", {}))
            self._loggers[wf_state.workflow_id] = WorkflowLogger(workflow_id=wf_state.workflow_id)
        return wf_state

    def save_workflow(self, workflow_id: str, file_path: Optional[str] = None) -> str:
        """Saves workflow state to JSON file."""
        with self._lock:
            if workflow_id not in self._workflows:
                raise KeyError(f"Workflow ID '{workflow_id}' not found.")
            wf_state = self._workflows[workflow_id]

        path = file_path or os.path.join(self.storage_dir, f"{workflow_id}.json")
        return wf_state.save_to_json(path)

    def delete_workflow(self, workflow_id: str) -> bool:
        """Deletes workflow entry from memory manager."""
        with self._lock:
            if workflow_id in self._workflows:
                del self._workflows[workflow_id]
                self._contexts.pop(workflow_id, None)
                self._loggers.pop(workflow_id, None)
                return True
            return False

    def duplicate_workflow(self, workflow_id: str, new_name: Optional[str] = None) -> WorkflowState:
        """Duplicates existing workflow configuration into a new workflow instance."""
        with self._lock:
            if workflow_id not in self._workflows:
                raise KeyError(f"Workflow ID '{workflow_id}' not found.")
            orig = self._workflows[workflow_id]

        new_id = f"WF-{uuid.uuid4().hex[:8].upper()}"
        name = new_name or f"{orig.name}_Copy"

        new_stages = {k: StageState(name=k, max_retries=v.max_retries) for k, v in orig.stages.items()}
        dup_state = WorkflowState(
            workflow_id=new_id,
            name=name,
            status=WorkflowStatus.PENDING,
            stages=new_stages,
            metadata=dict(orig.metadata),
        )

        with self._lock:
            self._workflows[new_id] = dup_state
            self._contexts[new_id] = WorkflowContext(config=dup_state.metadata.get("config", {}))
            self._loggers[new_id] = WorkflowLogger(workflow_id=new_id)

        return dup_state

    def execute_workflow(
        self,
        workflow_id: str,
        selected_stages: Optional[List[str]] = None,
        async_mode: bool = False,
    ) -> bool:
        """
        Executes workflow pipeline synchronously or asynchronously.

        Parameters
        ----------
        workflow_id : str
        selected_stages : Optional[List[str]]
        async_mode : bool, default=False

        Returns
        -------
        bool
            Execution success status.
        """
        with self._lock:
            if workflow_id not in self._workflows:
                raise KeyError(f"Workflow ID '{workflow_id}' not found.")
            wf_state = self._workflows[workflow_id]
            ctx = self._contexts[workflow_id]
            logger = self._loggers[workflow_id]

        logger.info(f"Starting execution for workflow '{wf_state.name}'")
        self.monitor.start_workflow_monitoring(wf_state)

        if async_mode:
            self.scheduler.submit_job(workflow_state=wf_state, context=ctx, priority=1)
            return True

        # Synchronous execution
        success = self.orchestrator.execute_pipeline(
            context=ctx,
            workflow_state=wf_state,
            selected_stages=selected_stages,
        )

        self.monitor.finish_workflow_monitoring(wf_state, success=success, error=wf_state.error_message)

        if success:
            logger.info("Workflow completed successfully.")
        else:
            logger.error(f"Workflow failed: {wf_state.error_message}")

        return success

    def pause_workflow(self, workflow_id: str) -> bool:
        """Pauses running workflow."""
        with self._lock:
            if workflow_id in self._workflows:
                self._workflows[workflow_id].status = WorkflowStatus.PAUSED
                self.event_bus.publish(WorkflowEvent(
                    event_type=WorkflowEventType.WORKFLOW_PAUSED, workflow_id=workflow_id
                ))
                return True
            return False

    def resume_workflow(self, workflow_id: str) -> bool:
        """Resumes paused workflow."""
        with self._lock:
            if workflow_id in self._workflows:
                self._workflows[workflow_id].status = WorkflowStatus.RUNNING
                self.event_bus.publish(WorkflowEvent(
                    event_type=WorkflowEventType.WORKFLOW_RESUMED, workflow_id=workflow_id
                ))
                return True
            return False

    def stop_workflow(self, workflow_id: str) -> bool:
        """Stops running workflow."""
        with self._lock:
            if workflow_id in self._workflows:
                self._workflows[workflow_id].status = WorkflowStatus.CANCELLED
                self.event_bus.publish(WorkflowEvent(
                    event_type=WorkflowEventType.WORKFLOW_STOPPED, workflow_id=workflow_id
                ))
                return True
            return False

    def cancel_workflow(self, workflow_id: str) -> bool:
        """Cancels workflow."""
        return self.stop_workflow(workflow_id)

    def restart_workflow(self, workflow_id: str) -> bool:
        """Resets stage states to PENDING and restarts execution."""
        with self._lock:
            if workflow_id not in self._workflows:
                return False
            wf_state = self._workflows[workflow_id]

        for st in wf_state.stages.values():
            st.status = WorkflowStatus.PENDING
            st.error = None
            st.duration = 0.0

        wf_state.status = WorkflowStatus.PENDING
        wf_state.progress_percentage = 0.0
        wf_state.error_message = None

        return self.execute_workflow(workflow_id)

    def queue_workflow(self, workflow_id: str, priority: int = 5, delay_seconds: float = 0.0) -> str:
        """Queues workflow in priority scheduler."""
        with self._lock:
            if workflow_id not in self._workflows:
                raise KeyError(f"Workflow ID '{workflow_id}' not found.")
            wf_state = self._workflows[workflow_id]
            ctx = self._contexts[workflow_id]

        return self.scheduler.submit_job(
            workflow_state=wf_state, context=ctx, priority=priority, delay_seconds=delay_seconds
        )

    def get_workflow(self, workflow_id: str) -> Optional[WorkflowState]:
        """Returns WorkflowState object."""
        with self._lock:
            return self._workflows.get(workflow_id)

    def list_workflows(self) -> List[WorkflowState]:
        """Returns list of all registered workflows."""
        with self._lock:
            return list(self._workflows.values())

    def shutdown(self) -> None:
        """Shuts down scheduler worker thread on application exit."""
        self.scheduler.stop()
