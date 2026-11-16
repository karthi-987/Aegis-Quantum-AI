"""
Aegis Quantum AI — Research Pipeline Integration & Automation Framework (Task 5.8).

Public API surface for the pipeline package.

Modules
-------
research_pipeline      : Complete lifecycle orchestration (dataset → train → eval → XAI → benchmark → report).
pipeline_manager       : Stage execution, dependency resolution, failure recovery, retry.
workflow_engine        : Sequential / conditional / partial / resume execution.
stage_runner           : Individual stage execution with timing and telemetry.
stage_registry         : Automatic registration of all pipeline stages.
configuration_manager  : Merges model / training / dataset / experiment configs from JSON / YAML / dict.
artifact_registry      : Tracks all pipeline artifacts (checkpoints, reports, figures, CSVs).
automation             : Single-command CLI entry points and automated workflow helpers.
pipeline_utils         : Validation, timing, dependency checks, cleanup, progress utilities.
"""

from app.pipeline.research_pipeline import ResearchPipeline, PipelineResult
from app.pipeline.pipeline_manager import PipelineManager, StageStatus
from app.pipeline.workflow_engine import WorkflowEngine, WorkflowDefinition
from app.pipeline.stage_runner import StageRunner, StageResult
from app.pipeline.stage_registry import StageRegistry, PipelineStage
from app.pipeline.configuration_manager import ConfigurationManager, PipelineConfig
from app.pipeline.artifact_registry import ArtifactRegistry, ArtifactRecord
from app.pipeline.automation import PipelineAutomation
from app.pipeline.pipeline_utils import (
    validate_pipeline_config,
    validate_stage_dependencies,
    format_pipeline_summary,
    compute_stage_timing,
    ensure_pipeline_dir,
)

__all__ = [
    # Core
    "ResearchPipeline",
    "PipelineResult",
    # Management
    "PipelineManager",
    "StageStatus",
    # Workflow
    "WorkflowEngine",
    "WorkflowDefinition",
    # Stage execution
    "StageRunner",
    "StageResult",
    # Registry
    "StageRegistry",
    "PipelineStage",
    # Configuration
    "ConfigurationManager",
    "PipelineConfig",
    # Artifacts
    "ArtifactRegistry",
    "ArtifactRecord",
    # Automation
    "PipelineAutomation",
    # Utilities
    "validate_pipeline_config",
    "validate_stage_dependencies",
    "format_pipeline_summary",
    "compute_stage_timing",
    "ensure_pipeline_dir",
]
