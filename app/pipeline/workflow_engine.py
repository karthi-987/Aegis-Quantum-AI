"""
Workflow Engine Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Flexible Workflow Definitions:
A ``WorkflowDefinition`` is a named, reusable specification of:

  - Which stages to execute.
  - Whether to run them sequentially or with conditional logic.
  - Which stages to skip.

The ``WorkflowEngine`` evaluates conditions, constructs the requested
stage list, and delegates to ``PipelineManager`` for execution.

Supported workflow modes
------------------------
- ``sequential``   — run stages in topological order.
- ``train_only``   — dataset + training.
- ``evaluate``     — evaluation only (assumes trained model in context).
- ``benchmark``    — benchmark + report.
- ``explain``      — explainability.
- ``full``         — all registered stages.
- ``resume``       — skip completed stages.
- ``custom``       — user-defined stage list.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from app.pipeline.pipeline_manager import PipelineManager
from app.pipeline.stage_registry import StageRegistry, build_default_registry
from app.pipeline.stage_runner import StageResult
from app.core.logging import logger


# ---------------------------------------------------------------------------
# WorkflowDefinition
# ---------------------------------------------------------------------------

BUILTIN_WORKFLOWS: Dict[str, List[str]] = {
    "train": ["dataset", "training"],
    "evaluate": ["evaluation"],
    "benchmark": ["benchmark", "report"],
    "explain": ["explainability", "report"],
    "dashboard": ["visualization"],
    "deployment": ["deployment"],
    "full": [
        "dataset", "training", "evaluation",
        "explainability", "benchmark", "report",
        "visualization", "deployment",
    ],
    "sequential": [
        "dataset", "training", "evaluation",
        "explainability", "benchmark", "report",
    ],
}


@dataclass
class WorkflowDefinition:
    """
    Named workflow specification.

    Attributes
    ----------
    name : str
        Unique workflow name.
    stages : List[str]
        Ordered list of stage names to execute.
    skip_stages : List[str]
        Stage names to skip even if in the stage list.
    conditions : Dict[str, Any]
        Optional conditions for conditional execution (reserved for extension).
    description : str
        Human-readable workflow description.
    """

    name: str
    stages: List[str] = field(default_factory=list)
    skip_stages: List[str] = field(default_factory=list)
    conditions: Dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def effective_stages(self) -> List[str]:
        """Return stages after removing any in ``skip_stages``."""
        return [s for s in self.stages if s not in self.skip_stages]


# ---------------------------------------------------------------------------
# WorkflowEngine
# ---------------------------------------------------------------------------

class WorkflowEngine:
    """
    Pipeline Workflow Evaluation Engine.

    Evaluates ``WorkflowDefinition`` objects and delegates stage execution
    to the ``PipelineManager``.

    Parameters
    ----------
    registry : Optional[StageRegistry], default=None
        Stage registry.  If ``None``, the default registry is built.
    max_retries : int, default=0
        Per-stage retry attempts.
    abort_on_failure : bool, default=True
        Stop execution when a mandatory stage fails.

    Examples
    --------
    >>> engine = WorkflowEngine()
    >>> results = engine.run_workflow("train", context={...})
    """

    def __init__(
        self,
        registry: Optional[StageRegistry] = None,
        max_retries: int = 0,
        abort_on_failure: bool = True,
    ) -> None:
        self.registry = registry or build_default_registry()
        self.manager = PipelineManager(
            registry=self.registry,
            max_retries=max_retries,
            abort_on_failure=abort_on_failure,
        )
        self._workflows: Dict[str, WorkflowDefinition] = {}
        self._register_builtin_workflows()

    # ── Built-in registration ─────────────────────────────────────────────────

    def _register_builtin_workflows(self) -> None:
        for name, stages in BUILTIN_WORKFLOWS.items():
            self._workflows[name] = WorkflowDefinition(
                name=name,
                stages=stages,
                description=f"Built-in workflow: {name}",
            )

    # ── Custom workflow registration ──────────────────────────────────────────

    def register_workflow(self, workflow: WorkflowDefinition) -> None:
        """Register a custom ``WorkflowDefinition``."""
        self._workflows[workflow.name] = workflow
        logger.debug(f"[WorkflowEngine] Registered workflow '{workflow.name}'.")

    def get_workflow(self, name: str) -> WorkflowDefinition:
        """Return a registered workflow by name."""
        if name not in self._workflows:
            raise KeyError(
                f"Unknown workflow '{name}'.  "
                f"Available: {sorted(self._workflows.keys())}"
            )
        return self._workflows[name]

    def list_workflows(self) -> List[str]:
        """Return sorted list of all registered workflow names."""
        return sorted(self._workflows.keys())

    # ── Execution ─────────────────────────────────────────────────────────────

    def run_workflow(
        self,
        workflow_name: str,
        context: Dict[str, Any],
        skip_stages: Optional[List[str]] = None,
        completed_stages: Optional[Set[str]] = None,
    ) -> Dict[str, StageResult]:
        """
        Execute a named workflow.

        Parameters
        ----------
        workflow_name : str
        context : Dict[str, Any]
            Shared pipeline context.
        skip_stages : Optional[List[str]]
            Additional stages to skip for this run.
        completed_stages : Optional[Set[str]]
            Already-completed stages (resume mode).

        Returns
        -------
        Dict[str, StageResult]
        """
        workflow = self.get_workflow(workflow_name)
        effective = workflow.effective_stages()
        if skip_stages:
            effective = [s for s in effective if s not in skip_stages]

        logger.info(
            f"[WorkflowEngine] Starting workflow '{workflow_name}' | "
            f"stages: {effective}"
        )
        return self.manager.execute(
            requested_stages=effective,
            context=context,
            completed_stages=completed_stages,
        )

    def run_custom(
        self,
        stages: List[str],
        context: Dict[str, Any],
        skip_stages: Optional[List[str]] = None,
        completed_stages: Optional[Set[str]] = None,
    ) -> Dict[str, StageResult]:
        """
        Execute an ad-hoc list of stages.

        Parameters
        ----------
        stages : List[str]
        context : Dict[str, Any]
        skip_stages : Optional[List[str]]
        completed_stages : Optional[Set[str]]

        Returns
        -------
        Dict[str, StageResult]
        """
        if skip_stages:
            stages = [s for s in stages if s not in skip_stages]
        logger.info(f"[WorkflowEngine] Running custom stage list: {stages}")
        return self.manager.execute(
            requested_stages=stages,
            context=context,
            completed_stages=completed_stages,
        )

    def run_partial(
        self,
        from_stage: str,
        context: Dict[str, Any],
        through_stage: Optional[str] = None,
    ) -> Dict[str, StageResult]:
        """
        Execute stages from ``from_stage`` up to (and including) ``through_stage``.

        Useful for re-running only the post-training portion of a pipeline.

        Parameters
        ----------
        from_stage : str
        context : Dict[str, Any]
        through_stage : Optional[str], default=None
            If ``None`` runs to the end of the full workflow.

        Returns
        -------
        Dict[str, StageResult]
        """
        all_stages = BUILTIN_WORKFLOWS["full"]
        try:
            start_idx = all_stages.index(from_stage)
        except ValueError:
            raise KeyError(f"Stage '{from_stage}' not in full workflow.")
        end_idx = len(all_stages)
        if through_stage:
            try:
                end_idx = all_stages.index(through_stage) + 1
            except ValueError:
                raise KeyError(f"Stage '{through_stage}' not in full workflow.")
        selected = all_stages[start_idx:end_idx]
        return self.run_custom(stages=selected, context=context)

    def resume(
        self,
        completed_stages: Set[str],
        context: Dict[str, Any],
        workflow_name: str = "full",
    ) -> Dict[str, StageResult]:
        """
        Resume a partially-completed workflow, skipping already-done stages.

        Parameters
        ----------
        completed_stages : Set[str]
            Stage names that have already been completed.
        context : Dict[str, Any]
        workflow_name : str, default='full'

        Returns
        -------
        Dict[str, StageResult]
        """
        logger.info(
            f"[WorkflowEngine] Resuming workflow '{workflow_name}', "
            f"skipping completed: {completed_stages}"
        )
        return self.run_workflow(
            workflow_name=workflow_name,
            context=context,
            completed_stages=completed_stages,
        )

    @property
    def last_results(self) -> Dict[str, StageResult]:
        """Stage results from the most recent execution."""
        return self.manager.stage_results
