"""
Workflow Executor Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowExecutor for executing individual pipeline stages with timing and retry handling.
"""

from typing import Dict, Any, Callable, Optional, Tuple
import time

from app.workflow.workflow_state import StageState, WorkflowStatus
from app.workflow.workflow_context import WorkflowContext
from app.workflow.workflow_events import WorkflowEventBus, WorkflowEvent, WorkflowEventType
from app.workflow.workflow_utils import WorkflowUtils


class WorkflowExecutor:
    """
    Stage Execution Unit managing stage handlers, retries, timing, and error handling.
    """

    def __init__(self, event_bus: Optional[WorkflowEventBus] = None):
        self.event_bus = event_bus or WorkflowEventBus()

    def execute_stage(
        self,
        stage_name: str,
        handler: Callable[[WorkflowContext], Dict[str, Any]],
        context: WorkflowContext,
        stage_state: StageState,
    ) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        """
        Executes a single pipeline stage.

        Parameters
        ----------
        stage_name : str
        handler : Callable[[WorkflowContext], Dict[str, Any]]
        context : WorkflowContext
        stage_state : StageState

        Returns
        -------
        Tuple[bool, Dict[str, Any], Optional[str]]
            (success, output_dict, error_message)
        """
        stage_state.status = WorkflowStatus.RUNNING
        stage_state.start_time = time.time()

        self.event_bus.publish(WorkflowEvent(
            event_type=WorkflowEventType.STAGE_STARTED,
            workflow_id=context.get("workflow_id", "WF-000"),
            stage_name=stage_name,
        ))

        def runner():
            return handler(context)

        success, result, last_exc = WorkflowUtils.retry_with_backoff(
            runner,
            max_retries=stage_state.max_retries,
            initial_delay=0.05,
            backoff_factor=1.5,
        )

        end_time = time.time()
        stage_state.end_time = end_time
        stage_state.duration = end_time - stage_state.start_time

        if success and isinstance(result, dict):
            stage_state.status = WorkflowStatus.COMPLETED
            stage_state.output_summary = result

            self.event_bus.publish(WorkflowEvent(
                event_type=WorkflowEventType.STAGE_FINISHED,
                workflow_id=context.get("workflow_id", "WF-000"),
                stage_name=stage_name,
                payload=result,
            ))
            return True, result, None
        else:
            err_msg = str(last_exc) if last_exc else "Stage handler failed to return output dictionary."
            stage_state.status = WorkflowStatus.FAILED
            stage_state.error = err_msg

            self.event_bus.publish(WorkflowEvent(
                event_type=WorkflowEventType.STAGE_FAILED,
                workflow_id=context.get("workflow_id", "WF-000"),
                stage_name=stage_name,
                payload={"error": err_msg},
            ))
            return False, {}, err_msg
