"""
Research Pipeline Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Single-Entry-Point Research Lifecycle:
``ResearchPipeline`` is the high-level façade that researchers interact with
directly.  It:

  1. Accepts a ``PipelineConfig`` (or dict / JSON path).
  2. Instantiates the model and all required sub-components.
  3. Delegates stage execution to ``WorkflowEngine``.
  4. Collects all outputs into a ``PipelineResult``.
  5. Persists the artifact registry and configuration snapshot.

Usage
-----
The entire research lifecycle — from raw CSV to SHAP explanations and
HTML reports — can be triggered with a single method call::

    pipeline = ResearchPipeline.from_dict({
        "pipeline_name": "aegis_experiment_1",
        "output_dir":    "results/exp1",
        "stages":        ["dataset", "training", "evaluation", "benchmark"],
        "model_config":  {"input_dim": 40, "num_qubits": 8},
        "training_config": {"epochs": 5, "batch_size": 32,
                            "dataset_path": "data/nsl_kdd.csv"},
    })
    result = pipeline.run()
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Union

import torch

from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig
from app.pipeline.configuration_manager import ConfigurationManager, PipelineConfig
from app.pipeline.artifact_registry import ArtifactRegistry
from app.pipeline.stage_registry import build_default_registry
from app.pipeline.workflow_engine import WorkflowEngine
from app.pipeline.stage_runner import StageResult
from app.pipeline.pipeline_utils import (
    format_pipeline_summary,
    safe_json_serialize,
    ensure_pipeline_dir,
)
from app.core.logging import logger


# ---------------------------------------------------------------------------
# PipelineResult
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """
    Container for all outputs of a completed pipeline run.

    Attributes
    ----------
    pipeline_name : str
    status : str
        Overall status: ``'SUCCESS'``, ``'PARTIAL'``, or ``'FAILED'``.
    stage_results : Dict[str, StageResult]
        Per-stage results.
    output_dir : str
        Root directory of all artifacts.
    artifacts : ArtifactRegistry
        Registry of all files produced.
    config : PipelineConfig
        The merged pipeline config used for this run.
    elapsed_sec : float
        Total wall-clock time.
    summary : str
        Human-readable ASCII pipeline summary.
    extra : Dict[str, Any]
        Any additional metadata.
    """

    pipeline_name: str
    status: str = "SUCCESS"
    stage_results: Dict[str, StageResult] = field(default_factory=dict)
    output_dir: str = ""
    artifacts: Optional[ArtifactRegistry] = None
    config: Optional[PipelineConfig] = None
    elapsed_sec: float = 0.0
    summary: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        stage_dicts = {k: v.to_dict() for k, v in self.stage_results.items()}
        return safe_json_serialize({
            "pipeline_name": self.pipeline_name,
            "status": self.status,
            "output_dir": self.output_dir,
            "elapsed_sec": self.elapsed_sec,
            "stage_results": stage_dicts,
            "artifacts": self.artifacts.to_dict() if self.artifacts else {},
            "config": self.config.to_dict() if self.config else {},
        })

    def succeeded(self) -> bool:
        return self.status in ("SUCCESS", "PARTIAL")


# ---------------------------------------------------------------------------
# ResearchPipeline
# ---------------------------------------------------------------------------

class ResearchPipeline:
    """
    Aegis Quantum AI Complete Research Pipeline.

    Orchestrates the entire lifecycle from raw data through training,
    evaluation, XAI, benchmarking, and reporting.

    Parameters
    ----------
    config : PipelineConfig
        Merged pipeline configuration.

    Examples
    --------
    >>> pipeline = ResearchPipeline(config=PipelineConfig(pipeline_name="exp1"))
    >>> result = pipeline.run(workflow="sequential")
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.output_dir = ensure_pipeline_dir(config.output_dir)

        self._registry = build_default_registry()
        self._workflow_engine = WorkflowEngine(registry=self._registry)
        self._artifact_registry = ArtifactRegistry(
            output_dir=os.path.join(self.output_dir, "artifacts")
        )
        self._last_result: Optional[PipelineResult] = None

    # ── Factory constructors ──────────────────────────────────────────────────

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ResearchPipeline":
        """Build a ``ResearchPipeline`` from a plain dictionary."""
        mgr = ConfigurationManager()
        mgr.load_dict(d)
        return cls(config=mgr.get_config())

    @classmethod
    def from_json(cls, path: str) -> "ResearchPipeline":
        """Build a ``ResearchPipeline`` from a JSON config file."""
        mgr = ConfigurationManager()
        mgr.load_json(path)
        return cls(config=mgr.get_config())

    @classmethod
    def from_config_manager(cls, mgr: ConfigurationManager) -> "ResearchPipeline":
        """Build from a pre-configured ``ConfigurationManager``."""
        return cls(config=mgr.get_config())

    # ── Model factory ─────────────────────────────────────────────────────────

    def _build_model(self) -> AegisQuantumAI:
        """Instantiate AegisQuantumAI from model_config overrides."""
        model_cfg = self.config.build_model_config()
        model = AegisQuantumAI(config=model_cfg)
        logger.info(
            f"[ResearchPipeline] Model instantiated | "
            f"params={model.parameter_count():,}"
        )
        return model

    # ── Context builder ───────────────────────────────────────────────────────

    def _build_context(self, model: AegisQuantumAI) -> Dict[str, Any]:
        """Assemble the initial shared pipeline context."""
        training_cfg = self.config.build_training_config()
        return {
            # Core objects
            "model": model,
            "model_config": model.config,
            "training_config": training_cfg,
            # Config namespaces
            "dataset_config": self.config.dataset_config or {},
            "benchmark_config": self.config.benchmark_config or {},
            "explainability_config": self.config.explainability_config or {},
            "dashboard_config": self.config.dashboard_config or {},
            # I/O
            "output_dir": self.output_dir,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            # Artifact registry (stages may register their outputs)
            "artifact_registry": self._artifact_registry,
        }

    # ── Main execution ────────────────────────────────────────────────────────

    def run(
        self,
        workflow: str = "sequential",
        stages: Optional[List[str]] = None,
        skip_stages: Optional[List[str]] = None,
        completed_stages: Optional[Set[str]] = None,
    ) -> PipelineResult:
        """
        Execute the research pipeline.

        Parameters
        ----------
        workflow : str, default='sequential'
            Named workflow (``'train'``, ``'evaluate'``, ``'benchmark'``,
            ``'explain'``, ``'full'``, ``'sequential'``, ``'resume'``).
            Ignored when ``stages`` is provided.
        stages : Optional[List[str]], default=None
            Explicit stage list override (takes priority over ``workflow``).
        skip_stages : Optional[List[str]], default=None
            Stages to skip within the chosen workflow.
        completed_stages : Optional[Set[str]], default=None
            Already-completed stages (resume mode).

        Returns
        -------
        PipelineResult
        """
        t_start = time.perf_counter()
        logger.info(
            f"[ResearchPipeline] ═══ STARTING '{self.config.pipeline_name}' "
            f"[workflow={workflow}] ═══"
        )

        # Export config snapshot
        config_path = os.path.join(self.output_dir, "pipeline_config.json")
        ConfigurationManager(base_config=self.config).export_json(config_path)

        # Build model and context
        model = self._build_model()
        context = self._build_context(model)

        # Execute workflow
        if stages is not None:
            stage_results = self._workflow_engine.run_custom(
                stages=stages,
                context=context,
                skip_stages=skip_stages,
                completed_stages=completed_stages,
            )
        elif completed_stages is not None:
            stage_results = self._workflow_engine.resume(
                completed_stages=completed_stages,
                context=context,
                workflow_name=workflow,
            )
        else:
            stage_results = self._workflow_engine.run_workflow(
                workflow_name=workflow,
                context=context,
                skip_stages=skip_stages,
            )

        # Determine overall status
        n_failed = sum(1 for r in stage_results.values() if r.failed)
        n_skipped = sum(1 for r in stage_results.values() if r.status == "SKIPPED")
        if n_failed == 0:
            overall_status = "SUCCESS"
        elif n_failed < len(stage_results) - n_skipped:
            overall_status = "PARTIAL"
        else:
            overall_status = "FAILED"

        elapsed = time.perf_counter() - t_start

        # Build summary
        summary = format_pipeline_summary(
            pipeline_name=self.config.pipeline_name,
            stage_results={k: v.to_dict() for k, v in stage_results.items()},
            total_elapsed_sec=elapsed,
        )
        logger.info(f"\n{summary}")

        # Save artifact registry
        reg_path = self._artifact_registry.save()
        self._artifact_registry.register(
            artifact_id="pipeline_config",
            artifact_type="json",
            stage="pipeline",
            path=config_path,
            description="Pipeline configuration snapshot",
        )

        result = PipelineResult(
            pipeline_name=self.config.pipeline_name,
            status=overall_status,
            stage_results=stage_results,
            output_dir=self.output_dir,
            artifacts=self._artifact_registry,
            config=self.config,
            elapsed_sec=round(elapsed, 3),
            summary=summary,
        )
        self._last_result = result

        # Save result JSON
        result_path = os.path.join(self.output_dir, "pipeline_result.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, default=str)

        logger.info(
            f"[ResearchPipeline] ═══ COMPLETED '{self.config.pipeline_name}' | "
            f"status={overall_status} | {elapsed:.1f}s ═══"
        )
        return result

    # ── Shortcut methods ──────────────────────────────────────────────────────

    def run_training(self) -> PipelineResult:
        """Execute dataset + training stages only."""
        return self.run(workflow="train")

    def run_evaluation(self, model: Optional[AegisQuantumAI] = None) -> PipelineResult:
        """Execute evaluation stage only (requires trained model in context)."""
        return self.run(stages=["evaluation"])

    def run_benchmark(self) -> PipelineResult:
        """Execute benchmark + report stages."""
        return self.run(workflow="benchmark")

    def run_explain(self) -> PipelineResult:
        """Execute explainability + report stages."""
        return self.run(workflow="explain")

    def run_full(self) -> PipelineResult:
        """Execute complete lifecycle (all stages)."""
        return self.run(workflow="full")

    def run_resume(self, completed_stages: Set[str]) -> PipelineResult:
        """Resume from previously completed stages."""
        return self.run(workflow="full", completed_stages=completed_stages)

    @property
    def last_result(self) -> Optional[PipelineResult]:
        """Result from the most recent run."""
        return self._last_result

    @property
    def artifact_registry(self) -> ArtifactRegistry:
        return self._artifact_registry

    @property
    def workflow_engine(self) -> WorkflowEngine:
        return self._workflow_engine
