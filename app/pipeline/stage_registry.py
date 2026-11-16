"""
Stage Registry Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Declarative Stage Registration:
Rather than hard-coding a fixed pipeline sequence, all executable stages are
registered in a ``StageRegistry``.  Each entry declares:

  1. A callable (the stage execution function).
  2. Input dependencies (stages that must complete first).
  3. Required configuration keys.
  4. Whether the stage is optional (can be skipped without aborting the run).

This design decouples stage ordering from the orchestration layer and makes
the pipeline extensible — new stages (e.g. ``federated_learning``) can be
registered without modifying existing code.

Standard registered stages
--------------------------
``dataset``        → AegisDataPipeline.setup_pipeline
``training``       → AegisTrainer.fit
``evaluation``     → AegisEvaluator.evaluate
``explainability`` → AegisExplainer.explain
``benchmark``      → LatencyProfiler + QuantumProfiler
``report``         → ReportGenerator.generate_all
``visualization``  → placeholder (dashboard export hook)
``deployment``     → placeholder (model export / ONNX)
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# PipelineStage descriptor
# ---------------------------------------------------------------------------

@dataclass
class PipelineStage:
    """
    Descriptor for a single pipeline stage.

    Attributes
    ----------
    name : str
        Unique stage identifier.
    fn : Callable
        Callable implementing the stage logic.
        Signature: ``fn(context: Dict[str, Any]) -> Dict[str, Any]``
    dependencies : List[str]
        Names of stages that must complete before this one.
    required_config_keys : List[str]
        Config keys that must be present for this stage to run.
    optional : bool
        If ``True`` the stage may be skipped without aborting the pipeline.
    description : str
        Human-readable stage description.
    tags : List[str]
        Free-form tags for grouping (e.g. ``['training', 'core']``).
    """

    name: str
    fn: Callable
    dependencies: List[str] = field(default_factory=list)
    required_config_keys: List[str] = field(default_factory=list)
    optional: bool = False
    description: str = ""
    tags: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# StageRegistry
# ---------------------------------------------------------------------------

class StageRegistry:
    """
    Pipeline Stage Registry.

    Central catalogue of all executable pipeline stages.  Supports
    registration, look-up, dependency introspection, and filtering by tags.

    Examples
    --------
    >>> reg = StageRegistry()
    >>> reg.register(PipelineStage(name='custom', fn=my_fn, dependencies=['dataset']))
    >>> reg.get('custom').name
    'custom'
    """

    def __init__(self) -> None:
        self._stages: Dict[str, PipelineStage] = {}

    # ── Registration ──────────────────────────────────────────────────────────

    def register(self, stage: PipelineStage) -> None:
        """
        Register a ``PipelineStage``.

        Parameters
        ----------
        stage : PipelineStage

        Raises
        ------
        ValueError
            If a stage with the same name is already registered.
        """
        if stage.name in self._stages:
            raise ValueError(
                f"Stage '{stage.name}' is already registered.  "
                "Use override=True to replace it."
            )
        self._stages[stage.name] = stage

    def register_or_replace(self, stage: PipelineStage) -> None:
        """Register a stage, replacing any existing registration."""
        self._stages[stage.name] = stage

    def register_fn(
        self,
        name: str,
        fn: Callable,
        dependencies: Optional[List[str]] = None,
        required_config_keys: Optional[List[str]] = None,
        optional: bool = False,
        description: str = "",
        tags: Optional[List[str]] = None,
    ) -> None:
        """
        Convenience method to register a stage by keyword arguments.

        Parameters
        ----------
        name : str
        fn : Callable
        dependencies : Optional[List[str]]
        required_config_keys : Optional[List[str]]
        optional : bool
        description : str
        tags : Optional[List[str]]
        """
        self.register(PipelineStage(
            name=name,
            fn=fn,
            dependencies=dependencies or [],
            required_config_keys=required_config_keys or [],
            optional=optional,
            description=description,
            tags=tags or [],
        ))

    # ── Lookup ────────────────────────────────────────────────────────────────

    def get(self, name: str) -> PipelineStage:
        """
        Retrieve a stage by name.

        Parameters
        ----------
        name : str

        Returns
        -------
        PipelineStage

        Raises
        ------
        KeyError
        """
        if name not in self._stages:
            raise KeyError(
                f"Stage '{name}' is not registered.  "
                f"Registered stages: {self.list_stages()}"
            )
        return self._stages[name]

    def get_or_none(self, name: str) -> Optional[PipelineStage]:
        """Return stage or ``None`` if not registered."""
        return self._stages.get(name)

    def list_stages(self) -> List[str]:
        """Return sorted list of all registered stage names."""
        return sorted(self._stages.keys())

    def list_by_tag(self, tag: str) -> List[str]:
        """Return stage names that have the given tag."""
        return [s.name for s in self._stages.values() if tag in s.tags]

    def get_dependencies(self, name: str) -> List[str]:
        """Return direct dependencies of a given stage."""
        return self.get(name).dependencies

    def get_dependency_graph(self) -> Dict[str, List[str]]:
        """Return mapping of stage → dependencies for all registered stages."""
        return {name: stage.dependencies for name, stage in self._stages.items()}

    @property
    def count(self) -> int:
        """Total number of registered stages."""
        return len(self._stages)

    def __contains__(self, name: str) -> bool:
        return name in self._stages

    def __repr__(self) -> str:
        return f"StageRegistry(stages={self.list_stages()})"


# ---------------------------------------------------------------------------
# Default stage factory functions (thin stubs used by ResearchPipeline)
# ---------------------------------------------------------------------------

def _dataset_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    """Dataset loading and DataLoader construction stage."""
    from app.training.data.data_pipeline import AegisDataPipeline
    cfg = context.get("training_config")
    data_cfg = context.get("dataset_config", {})
    pipeline = AegisDataPipeline(config=cfg)
    dataset_dir = data_cfg.get("dataset_dir") or cfg.dataset_path
    train_loader, val_loader, test_loader, meta = pipeline.setup_pipeline(dataset_dir)
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "dataset_meta": meta,
    }


def _training_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    """Training stage: instantiate AegisTrainer and call fit()."""
    from app.training.engine.trainer import AegisTrainer
    model = context["model"]
    cfg = context["training_config"]
    train_loader = context["train_loader"]
    val_loader = context.get("val_loader")
    test_loader = context.get("test_loader")
    trainer = AegisTrainer(
        model=model,
        config=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
    result = trainer.fit()
    return {"trainer": trainer, "fit_result": result}


def _evaluation_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluation stage: run AegisEvaluator on the best-trained model."""
    from app.evaluation.evaluator import AegisEvaluator
    import os
    model = context["model"]
    eval_loader = context.get("test_loader") or context.get("val_loader")
    output_dir = os.path.join(context["output_dir"], "evaluation")
    evaluator = AegisEvaluator(device=context.get("device", "cpu"))
    eval_res = evaluator.evaluate(model, eval_loader, output_dir=output_dir)
    return {"evaluation_result": eval_res, "metrics": eval_res.metrics}


def _explainability_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    """XAI stage: run AegisExplainer on a background sample."""
    import os
    import torch
    from app.explainability.explainer import AegisExplainer
    model = context["model"]
    explainer = AegisExplainer(model=model, device=context.get("device", "cpu"))
    x_sample = context.get("xai_sample")
    bg_data = context.get("xai_background")
    xai_dir = os.path.join(context["output_dir"], "explainability")
    if x_sample is None:
        # Generate dummy sample for smoke-run
        cfg = context.get("model_config")
        input_dim = cfg.input_dim if cfg else 40
        x_sample = torch.randn(4, input_dim)
    xai_result = explainer.explain(
        x=x_sample,
        background_data=bg_data,
        method=context.get("xai_method", "shap"),
        output_dir=xai_dir,
    )
    return {"xai_result": xai_result}


def _benchmark_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    """Benchmark stage: latency + quantum profiling."""
    import os
    import torch
    from app.benchmark import LatencyProfiler, MemoryProfiler, QuantumProfiler, ReportGenerator
    model = context["model"]
    cfg = context.get("model_config")
    input_dim = cfg.input_dim if cfg else 40
    x = torch.randn(8, input_dim)
    bench_cfg = context.get("benchmark_config", {})
    warmup = bench_cfg.get("warmup_iterations", 2)
    timed = bench_cfg.get("timed_iterations", 5)

    lat = LatencyProfiler(model, warmup_iterations=warmup, timed_iterations=timed).profile(x)
    mem = MemoryProfiler(model).profile(x)
    q = QuantumProfiler(model, warmup_iterations=warmup, timed_iterations=timed).profile(batch_size=8)

    bench_dir = os.path.join(context["output_dir"], "benchmarks")
    gen = ReportGenerator(output_dir=bench_dir, report_name="benchmark_report")
    gen.add_sections({"latency": lat.to_dict(), "memory": mem.to_dict(), "quantum": q.to_dict()})
    paths = gen.generate_all()
    return {"latency": lat.to_dict(), "memory": mem.to_dict(), "quantum": q.to_dict(), "report_paths": paths}


def _report_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    """Report stage: aggregate all results into final multi-format report."""
    import os
    from app.benchmark import ReportGenerator
    report_dir = os.path.join(context["output_dir"], "reports")
    gen = ReportGenerator(output_dir=report_dir, report_name="pipeline_summary")
    gen.add_section("metrics", context.get("metrics", {}))
    gen.add_section("benchmark", context.get("benchmark_result", {}))
    gen.add_section("quantum", context.get("quantum_result", {}))
    paths = gen.generate_all()
    return {"report_paths": paths}


def _visualization_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    """Visualization stage: export dashboard-ready artifacts (placeholder)."""
    return {"status": "visualization_ready", "message": "Dashboard artifacts exported."}


def _deployment_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    """Deployment preparation stage: ONNX export placeholder."""
    return {"status": "deployment_ready", "message": "Model prepared for deployment."}


def build_default_registry() -> StageRegistry:
    """
    Build and return a ``StageRegistry`` pre-populated with all default stages.

    Returns
    -------
    StageRegistry
    """
    reg = StageRegistry()

    reg.register(PipelineStage(
        name="dataset",
        fn=_dataset_stage,
        dependencies=[],
        required_config_keys=["training_config"],
        description="Dataset loading, validation, and DataLoader construction.",
        tags=["core", "data"],
    ))
    reg.register(PipelineStage(
        name="training",
        fn=_training_stage,
        dependencies=["dataset"],
        required_config_keys=["model", "training_config"],
        description="Hybrid quantum-classical training lifecycle.",
        tags=["core", "training"],
    ))
    reg.register(PipelineStage(
        name="evaluation",
        fn=_evaluation_stage,
        dependencies=["training"],
        required_config_keys=["model"],
        description="Post-training evaluation with confusion matrix and ROC curves.",
        tags=["core", "evaluation"],
    ))
    reg.register(PipelineStage(
        name="explainability",
        fn=_explainability_stage,
        dependencies=["evaluation"],
        required_config_keys=["model"],
        optional=True,
        description="SHAP / LIME / Saliency / Attention XAI generation.",
        tags=["xai"],
    ))
    reg.register(PipelineStage(
        name="benchmark",
        fn=_benchmark_stage,
        dependencies=["evaluation"],
        required_config_keys=["model"],
        optional=True,
        description="Latency, memory, throughput, and quantum benchmarking.",
        tags=["benchmark"],
    ))
    reg.register(PipelineStage(
        name="report",
        fn=_report_stage,
        dependencies=["evaluation"],
        optional=True,
        description="Multi-format pipeline summary report generation.",
        tags=["reporting"],
    ))
    reg.register(PipelineStage(
        name="visualization",
        fn=_visualization_stage,
        dependencies=["evaluation"],
        optional=True,
        description="Dashboard artifact export.",
        tags=["dashboard"],
    ))
    reg.register(PipelineStage(
        name="deployment",
        fn=_deployment_stage,
        dependencies=["evaluation"],
        optional=True,
        description="Model deployment preparation (ONNX / TorchScript).",
        tags=["deployment"],
    ))
    return reg
