"""
Pipeline Manager Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Dependency-Aware Stage Orchestration:
The ``PipelineManager`` is the execution layer between the high-level
``ResearchPipeline`` and the low-level ``StageRunner``.  It is responsible
for:

  1. Resolving stage execution order using topological sort.
  2. Skipping stages not in the ``requested_stages`` set.
  3. Aborting on mandatory-stage failure (propagating ``FAILED`` status).
  4. Collecting per-stage ``StageResult`` objects.
  5. Maintaining a shared mutable ``context`` dict that stages write to and
     read from.
  6. Providing progress reporting (stage %, elapsed time).
"""

import time
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from app.pipeline.stage_registry import StageRegistry, PipelineStage
from app.pipeline.stage_runner import StageRunner, StageResult
from app.pipeline.pipeline_utils import validate_stage_dependencies, progress_bar_str
from app.core.logging import logger


class StageStatus(str, Enum):
    """Stage execution status codes."""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    RETRY_EXHAUSTED = "RETRY_EXHAUSTED"


class PipelineManager:
    """
    Dependency-Aware Pipeline Stage Orchestrator.

    Resolves dependency order, executes stages, propagates the shared
    context, and collects results.

    Parameters
    ----------
    registry : StageRegistry
        Pre-populated stage registry.
    max_retries : int, default=0
        Per-stage retry attempts on failure.
    retry_delay_sec : float, default=0.5
        Seconds between retry attempts.
    abort_on_failure : bool, default=True
        If ``True``, stops the pipeline when a mandatory stage fails.

    Examples
    --------
    >>> mgr = PipelineManager(registry=my_registry)
    >>> results = mgr.execute(
    ...     requested_stages=["dataset", "training"],
    ...     context={"model": model, "training_config": cfg}
    ... )
    """

    def __init__(
        self,
        registry: StageRegistry,
        max_retries: int = 0,
        retry_delay_sec: float = 0.5,
        abort_on_failure: bool = True,
    ) -> None:
        self.registry = registry
        self.abort_on_failure = abort_on_failure
        self._runner = StageRunner(
            max_retries=max_retries,
            retry_delay_sec=retry_delay_sec,
        )
        self._stage_results: Dict[str, StageResult] = {}
        self._stage_statuses: Dict[str, StageStatus] = {}

    # ── Execution ─────────────────────────────────────────────────────────────

    def execute(
        self,
        requested_stages: List[str],
        context: Dict[str, Any],
        completed_stages: Optional[Set[str]] = None,
    ) -> Dict[str, StageResult]:
        """
        Execute requested stages in dependency order.

        Parameters
        ----------
        requested_stages : List[str]
            Stage names to execute.
        context : Dict[str, Any]
            Shared mutable pipeline context.  Stages may read/write keys
            to pass data to downstream stages.
        completed_stages : Optional[Set[str]], default=None
            Stages already completed (used for resume mode).

        Returns
        -------
        Dict[str, StageResult]
            Mapping from stage name → ``StageResult``.
        """
        self._stage_results = {}
        self._stage_statuses = {}
        completed: Set[str] = set(completed_stages or [])

        # Build full dependency graph for requested stages
        all_needed = self._resolve_transitive_deps(requested_stages)

        # Topological sort
        dep_graph = {
            s: self.registry.get(s).dependencies
            for s in all_needed if s in self.registry
        }
        try:
            execution_order = validate_stage_dependencies(
                list(all_needed), dep_graph
            )
        except ValueError as exc:
            logger.error(f"[PipelineManager] Dependency resolution failed: {exc}")
            raise

        # Initialise status table
        for name in execution_order:
            self._stage_statuses[name] = StageStatus.PENDING

        total = len(execution_order)
        logger.info(
            f"[PipelineManager] Execution order ({total} stages): "
            f"{' → '.join(execution_order)}"
        )

        pipeline_start = time.perf_counter()

        for idx, stage_name in enumerate(execution_order, start=1):
            bar = progress_bar_str(idx - 1, total, width=20, label=stage_name)
            logger.info(f"[PipelineManager] {bar}")

            # ── Already completed (resume) ────────────────────────────────────
            if stage_name in completed:
                skip_result = self._runner.skip(stage_name, reason="already_completed")
                self._stage_results[stage_name] = skip_result
                self._stage_statuses[stage_name] = StageStatus.SKIPPED
                continue

            # ── Not in requested set → skip ───────────────────────────────────
            if stage_name not in requested_stages and stage_name not in self._get_mandatory_deps(requested_stages):
                stage = self.registry.get_or_none(stage_name)
                if stage and stage.optional:
                    skip_result = self._runner.skip(stage_name, reason="not_requested")
                    self._stage_results[stage_name] = skip_result
                    self._stage_statuses[stage_name] = StageStatus.SKIPPED
                    continue

            # ── Dependency failure check ──────────────────────────────────────
            stage = self.registry.get(stage_name)
            dep_failed = [
                d for d in stage.dependencies
                if self._stage_statuses.get(d, StageStatus.PENDING)
                in (StageStatus.FAILED, StageStatus.RETRY_EXHAUSTED)
            ]
            if dep_failed:
                skip_result = self._runner.skip(
                    stage_name,
                    reason=f"dependency_failed:{dep_failed}"
                )
                self._stage_results[stage_name] = skip_result
                self._stage_statuses[stage_name] = StageStatus.SKIPPED
                if self.abort_on_failure and not stage.optional:
                    logger.error(
                        f"[PipelineManager] Aborting: mandatory dependency "
                        f"'{dep_failed}' of '{stage_name}' failed."
                    )
                    break
                continue

            # ── Execute ───────────────────────────────────────────────────────
            self._stage_statuses[stage_name] = StageStatus.RUNNING
            result = self._runner.run(stage_name, stage.fn, context)

            self._stage_results[stage_name] = result

            if result.succeeded:
                self._stage_statuses[stage_name] = StageStatus.SUCCESS
                # Merge stage outputs into shared context
                context.update(result.output)
            else:
                self._stage_statuses[stage_name] = StageStatus(result.status)
                if self.abort_on_failure and not stage.optional:
                    logger.error(
                        f"[PipelineManager] Aborting pipeline: "
                        f"mandatory stage '{stage_name}' failed."
                    )
                    break

        total_elapsed = time.perf_counter() - pipeline_start
        passed = sum(1 for r in self._stage_results.values() if r.succeeded)
        failed = sum(1 for r in self._stage_results.values() if r.failed)
        skipped = sum(1 for r in self._stage_results.values() if r.status == "SKIPPED")

        logger.info(
            f"[PipelineManager] Pipeline complete in {total_elapsed:.1f}s | "
            f"✔{passed} ✖{failed} ⊘{skipped}"
        )
        return self._stage_results

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _resolve_transitive_deps(self, stage_names: List[str]) -> Set[str]:
        """
        Recursively collect all transitive dependencies for the given stages.
        """
        needed: Set[str] = set(stage_names)
        frontier = list(stage_names)
        while frontier:
            current = frontier.pop()
            stage = self.registry.get_or_none(current)
            if stage is None:
                continue
            for dep in stage.dependencies:
                if dep not in needed:
                    needed.add(dep)
                    frontier.append(dep)
        return needed

    def _get_mandatory_deps(self, requested_stages: List[str]) -> Set[str]:
        """Return transitive dependencies of all requested stages."""
        all_deps: Set[str] = set()
        for s in requested_stages:
            stage = self.registry.get_or_none(s)
            if stage:
                all_deps.update(stage.dependencies)
        return all_deps

    @property
    def stage_results(self) -> Dict[str, StageResult]:
        """Read-only view of all stage results from the last execution."""
        return dict(self._stage_results)

    @property
    def stage_statuses(self) -> Dict[str, StageStatus]:
        """Read-only view of all stage statuses from the last execution."""
        return dict(self._stage_statuses)

    def is_pipeline_successful(self) -> bool:
        """Return ``True`` if all non-skipped stages succeeded."""
        return all(
            r.succeeded or r.status == "SKIPPED"
            for r in self._stage_results.values()
        )
