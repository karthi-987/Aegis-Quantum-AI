"""
Workflow Scheduler Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowScheduler managing priority queue execution, delayed schedules, and thread pool workers.
"""

from dataclasses import dataclass, field
import heapq
import queue
import threading
import time
from typing import Dict, Any, List, Optional, Callable

from app.workflow.workflow_state import WorkflowState, WorkflowStatus
from app.workflow.workflow_context import WorkflowContext
from app.workflow.pipeline_orchestrator import PipelineOrchestrator
from app.workflow.workflow_events import WorkflowEventBus, WorkflowEvent, WorkflowEventType


@dataclass(order=True)
class ScheduledJob:
    """Scheduled Job wrapper with priority queue ordering."""
    priority: int
    scheduled_time: float
    job_id: str = field(compare=False)
    workflow_state: WorkflowState = field(compare=False)
    context: WorkflowContext = field(compare=False)


class WorkflowScheduler:
    """
    Priority Execution Scheduler and Background Thread Pool Worker for Workflows.
    """

    def __init__(self, event_bus: Optional[WorkflowEventBus] = None):
        self.event_bus = event_bus or WorkflowEventBus()
        self.orchestrator = PipelineOrchestrator(event_bus=self.event_bus)
        self._lock = threading.RLock()

        self._job_queue: List[ScheduledJob] = []
        self._active_jobs: Dict[str, ScheduledJob] = {}
        self._completed_jobs: Dict[str, ScheduledJob] = {}

        self._worker_thread: Optional[threading.Thread] = None
        self._is_running = False

    def start(self) -> None:
        """Starts background scheduler worker thread."""
        with self._lock:
            if not self._is_running:
                self._is_running = True
                self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
                self._worker_thread.start()

    def stop(self) -> None:
        """Stops background scheduler worker thread."""
        with self._lock:
            self._is_running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

    def submit_job(
        self,
        workflow_state: WorkflowState,
        context: Optional[WorkflowContext] = None,
        priority: int = 5,
        delay_seconds: float = 0.0,
    ) -> str:
        """
        Submits workflow to priority scheduler queue.

        Parameters
        ----------
        workflow_state : WorkflowState
        context : Optional[WorkflowContext]
        priority : int, default=5 (lower number = higher priority)
        delay_seconds : float, default=0.0

        Returns
        -------
        str
            Workflow Job ID.
        """
        ctx = context or WorkflowContext(config=workflow_state.metadata.get("config", {}))
        sched_time = time.time() + max(0.0, delay_seconds)

        job = ScheduledJob(
            priority=priority,
            scheduled_time=sched_time,
            job_id=workflow_state.workflow_id,
            workflow_state=workflow_state,
            context=ctx,
        )

        with self._lock:
            heapq.heappush(self._job_queue, job)

        return job.job_id

    def _worker_loop(self) -> None:
        """Background thread execution loop popping scheduled jobs when due."""
        while self._is_running:
            job_to_run: Optional[ScheduledJob] = None
            now = time.time()

            with self._lock:
                if self._job_queue and self._job_queue[0].scheduled_time <= now:
                    job_to_run = heapq.heappop(self._job_queue)
                    self._active_jobs[job_to_run.job_id] = job_to_run

            if job_to_run:
                self._execute_job(job_to_run)
            else:
                time.sleep(0.05)

    def _execute_job(self, job: ScheduledJob) -> None:
        """Executes job via PipelineOrchestrator."""
        try:
            deps = job.workflow_state.metadata.get("dependencies", {})
            stage_order = list(job.workflow_state.stages.keys())
            self.orchestrator.execute_pipeline(
                context=job.context,
                workflow_state=job.workflow_state,
                selected_stages=stage_order,
            )
        except Exception as exc:
            job.workflow_state.status = WorkflowStatus.FAILED
            job.workflow_state.error_message = str(exc)
        finally:
            with self._lock:
                if job.job_id in self._active_jobs:
                    del self._active_jobs[job.job_id]
                self._completed_jobs[job.job_id] = job

    def get_queue_length(self) -> int:
        """Returns number of pending jobs in queue."""
        with self._lock:
            return len(self._job_queue)

    def get_active_count(self) -> int:
        """Returns number of active running jobs."""
        with self._lock:
            return len(self._active_jobs)
