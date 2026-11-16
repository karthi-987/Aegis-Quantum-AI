"""
Workflow Templates Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowTemplates factory class providing pre-configured standard pipeline workflows.
"""

from typing import Dict, Any, Optional
from app.workflow.workflow_builder import WorkflowBuilder
from app.workflow.workflow_state import WorkflowState


class WorkflowTemplates:
    """
    Pre-Configured Workflow Factory Templates for Common AI Lifecycles.
    """

    @staticmethod
    def training_only(name: str = "Training_Only_Pipeline", config: Optional[Dict[str, Any]] = None) -> WorkflowState:
        """Constructs Training Only Pipeline (Dataset -> Preprocessing -> Model Init -> Training -> Checkpoint Export)."""
        b = WorkflowBuilder(name=name)
        if config:
            for k, v in config.items():
                b.set_config(k, v)

        return (
            b.add_stage("dataset_loading")
            .add_stage("preprocessing", dependencies=["dataset_loading"])
            .add_stage("model_initialization", dependencies=["preprocessing"])
            .add_stage("training", dependencies=["model_initialization"])
            .add_stage("model_export", dependencies=["training"])
            .build()
        )

    @staticmethod
    def inference_only(name: str = "Inference_Only_Pipeline", config: Optional[Dict[str, Any]] = None) -> WorkflowState:
        """Constructs Inference Only Pipeline (Dataset -> Preprocessing -> Model Init -> Evaluation)."""
        b = WorkflowBuilder(name=name)
        if config:
            for k, v in config.items():
                b.set_config(k, v)

        return (
            b.add_stage("dataset_loading")
            .add_stage("preprocessing", dependencies=["dataset_loading"])
            .add_stage("model_initialization", dependencies=["preprocessing"])
            .add_stage("evaluation", dependencies=["model_initialization"])
            .build()
        )

    @staticmethod
    def evaluation_only(name: str = "Evaluation_Only_Pipeline", config: Optional[Dict[str, Any]] = None) -> WorkflowState:
        """Constructs Evaluation Only Pipeline."""
        return WorkflowTemplates.inference_only(name=name, config=config)

    @staticmethod
    def benchmark_pipeline(name: str = "Benchmark_Pipeline", config: Optional[Dict[str, Any]] = None) -> WorkflowState:
        """Constructs Benchmark Pipeline (Model Init -> Benchmark)."""
        b = WorkflowBuilder(name=name)
        if config:
            for k, v in config.items():
                b.set_config(k, v)

        return (
            b.add_stage("model_initialization")
            .add_stage("benchmark", dependencies=["model_initialization"])
            .build()
        )

    @staticmethod
    def research_pipeline(name: str = "Research_Pipeline", config: Optional[Dict[str, Any]] = None) -> WorkflowState:
        """Constructs Research Pipeline (Dataset -> Preprocessing -> Model Init -> Training -> Evaluation -> Benchmark -> Experiment Tracking)."""
        b = WorkflowBuilder(name=name)
        if config:
            for k, v in config.items():
                b.set_config(k, v)

        return (
            b.add_stage("dataset_loading")
            .add_stage("preprocessing", dependencies=["dataset_loading"])
            .add_stage("model_initialization", dependencies=["preprocessing"])
            .add_stage("training", dependencies=["model_initialization"])
            .add_stage("evaluation", dependencies=["training"])
            .add_stage("benchmark", dependencies=["evaluation"])
            .add_stage("experiment_tracking", dependencies=["benchmark"])
            .build()
        )

    @staticmethod
    def publication_pipeline(name: str = "Publication_Pipeline", config: Optional[Dict[str, Any]] = None) -> WorkflowState:
        """Constructs Publication Pipeline (Research Pipeline + IEEE Report Generation)."""
        b = WorkflowBuilder(name=name)
        if config:
            for k, v in config.items():
                b.set_config(k, v)

        return (
            b.add_stage("dataset_loading")
            .add_stage("preprocessing", dependencies=["dataset_loading"])
            .add_stage("model_initialization", dependencies=["preprocessing"])
            .add_stage("training", dependencies=["model_initialization"])
            .add_stage("evaluation", dependencies=["training"])
            .add_stage("benchmark", dependencies=["evaluation"])
            .add_stage("experiment_tracking", dependencies=["benchmark"])
            .add_stage("ieee_report_generation", dependencies=["experiment_tracking"])
            .build()
        )

    @staticmethod
    def full_end_to_end_pipeline(name: str = "Full_End_To_End_Pipeline", config: Optional[Dict[str, Any]] = None) -> WorkflowState:
        """Constructs Full End-to-End Automated Pipeline (All 12 Stages)."""
        b = WorkflowBuilder(name=name)
        if config:
            for k, v in config.items():
                b.set_config(k, v)

        stages = [
            "dataset_loading",
            "data_validation",
            "preprocessing",
            "model_initialization",
            "training",
            "optimization",
            "evaluation",
            "benchmark",
            "experiment_tracking",
            "ieee_report_generation",
            "model_export",
            "deployment",
        ]

        prev = None
        for st in stages:
            deps = [prev] if prev else []
            b.add_stage(st, dependencies=deps)
            prev = st

        return b.build()
