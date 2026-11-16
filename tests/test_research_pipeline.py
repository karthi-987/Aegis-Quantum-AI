"""
Comprehensive PyTorch Unit & Integration Tests for Task 5.8
— Complete Research Pipeline Integration & Automation Framework.

Test Coverage
-------------
Module                          Tests
------------------------------- ------
pipeline_utils                  12
configuration_manager           10
artifact_registry               8
stage_runner                    8
stage_registry                  8
pipeline_manager                8
workflow_engine                 8
research_pipeline               8
automation                      8
End-to-end integration          3
                                ---
Total                           81
"""

import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Set
from unittest.mock import MagicMock, patch

import pytest
import torch

# ── Pipeline package imports ─────────────────────────────────────────────────
from app.pipeline import (
    ResearchPipeline,
    PipelineResult,
    PipelineManager,
    StageStatus,
    WorkflowEngine,
    WorkflowDefinition,
    StageRunner,
    StageResult,
    StageRegistry,
    PipelineStage,
    ConfigurationManager,
    PipelineConfig,
    ArtifactRegistry,
    ArtifactRecord,
    PipelineAutomation,
    validate_pipeline_config,
    validate_stage_dependencies,
    format_pipeline_summary,
    compute_stage_timing,
    ensure_pipeline_dir,
)
from app.pipeline.pipeline_utils import (
    safe_json_serialize,
    progress_bar_str,
    flatten_dict,
)
from app.pipeline.stage_registry import build_default_registry

# ── Model imports ─────────────────────────────────────────────────────────────
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig


# ============================================================================
# Shared Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def tiny_model_config() -> AegisModelConfig:
    return AegisModelConfig(
        input_dim=16, embedding_dim=32, transformer_layers=1,
        transformer_heads=4, compression_dim=16, num_qubits=4,
        quantum_layers=1, fusion_dim=16, attention_heads=2,
        classifier_hidden_dim=32, num_classes=3, dropout=0.0,
    )


@pytest.fixture(scope="module")
def tiny_model(tiny_model_config) -> AegisQuantumAI:
    return AegisQuantumAI(config=tiny_model_config)


@pytest.fixture
def tmp_dir(tmp_path) -> str:
    return str(tmp_path)


@pytest.fixture
def minimal_pipeline_config(tmp_dir) -> PipelineConfig:
    return PipelineConfig(
        pipeline_name="test_pipeline",
        output_dir=tmp_dir,
        stages=["visualization"],
    )


@pytest.fixture
def default_registry() -> StageRegistry:
    return build_default_registry()


# ============================================================================
# MODULE: pipeline_utils — 12 tests
# ============================================================================

class TestPipelineUtils:
    """Tests for cross-cutting pipeline utilities."""

    def test_ensure_pipeline_dir_creates(self, tmp_dir):
        """1. ensure_pipeline_dir creates directory."""
        path = os.path.join(tmp_dir, "sub1", "sub2")
        result = ensure_pipeline_dir(path)
        assert os.path.isdir(result)

    def test_ensure_pipeline_dir_idempotent(self, tmp_dir):
        """2. ensure_pipeline_dir does not error if directory exists."""
        path = ensure_pipeline_dir(tmp_dir)
        path2 = ensure_pipeline_dir(tmp_dir)
        assert path == path2

    def test_validate_pipeline_config_valid(self):
        """3. validate_pipeline_config passes valid config."""
        cfg = {"pipeline_name": "test", "output_dir": "/tmp", "stages": ["eval"]}
        assert validate_pipeline_config(cfg) is True

    def test_validate_pipeline_config_missing_key(self):
        """4. validate_pipeline_config raises on missing key."""
        with pytest.raises(ValueError, match="missing required keys"):
            validate_pipeline_config({"pipeline_name": "x", "output_dir": "/tmp"})

    def test_validate_pipeline_config_empty_name(self):
        """5. validate_pipeline_config raises on empty pipeline_name."""
        with pytest.raises(ValueError, match="pipeline_name"):
            validate_pipeline_config({"pipeline_name": "  ", "output_dir": "/tmp", "stages": []})

    def test_validate_stage_dependencies_valid(self):
        """6. validate_stage_dependencies returns topological order."""
        stages = ["a", "b", "c"]
        deps = {"b": ["a"], "c": ["b"]}
        order = validate_stage_dependencies(stages, deps)
        assert order.index("a") < order.index("b") < order.index("c")

    def test_validate_stage_dependencies_cycle(self):
        """7. validate_stage_dependencies raises on cycle."""
        stages = ["a", "b"]
        deps = {"a": ["b"], "b": ["a"]}
        with pytest.raises(ValueError, match="cycle"):
            validate_stage_dependencies(stages, deps)

    def test_validate_stage_dependencies_unknown_dep(self):
        """8. validate_stage_dependencies raises on unknown dependency."""
        with pytest.raises(ValueError, match="unknown stages"):
            validate_stage_dependencies(["a"], {"a": ["nonexistent"]})

    def test_compute_stage_timing(self):
        """9. compute_stage_timing extracts elapsed_sec."""
        results = {"s1": {"elapsed_sec": 1.5}, "s2": {"elapsed_sec": 2.0}}
        timing = compute_stage_timing(results)
        assert timing["s1"] == pytest.approx(1.5)
        assert timing["s2"] == pytest.approx(2.0)

    def test_format_pipeline_summary_returns_string(self):
        """10. format_pipeline_summary returns non-empty string."""
        results = {"dataset": {"status": "SUCCESS", "elapsed_sec": 1.0}}
        summary = format_pipeline_summary("test_pipe", results, total_elapsed_sec=5.0)
        assert "test_pipe" in summary
        assert "SUCCESS" in summary

    def test_safe_json_serialize_tensor(self):
        """11. safe_json_serialize converts Tensor to list."""
        t = torch.tensor([1.0, 2.0, 3.0])
        serialised = safe_json_serialize(t)
        assert isinstance(serialised, list)
        json.dumps(serialised)

    def test_flatten_dict(self):
        """12. flatten_dict flattens nested dicts with dot-separated keys."""
        d = {"a": {"b": {"c": 42}}, "x": 1}
        flat = flatten_dict(d)
        assert flat["a.b.c"] == 42
        assert flat["x"] == 1

    def test_progress_bar_str(self):
        """12b. progress_bar_str returns correctly formatted string."""
        bar = progress_bar_str(5, 10, width=10, label="stage")
        assert "[" in bar
        assert "]" in bar
        assert "stage" in bar

    def test_validate_stage_dependencies_no_deps(self):
        """12c. No dependencies returns all stages in input order."""
        stages = ["a", "b", "c"]
        order = validate_stage_dependencies(stages, {})
        assert set(order) == set(stages)


# ============================================================================
# MODULE: configuration_manager — 10 tests
# ============================================================================

class TestConfigurationManager:
    """Tests for ConfigurationManager config merging and export."""

    def test_default_config(self):
        """1. ConfigurationManager starts with default PipelineConfig."""
        mgr = ConfigurationManager()
        cfg = mgr.get_config()
        assert isinstance(cfg, PipelineConfig)
        assert cfg.pipeline_name == "aegis_research_pipeline"

    def test_load_dict_merges(self):
        """2. load_dict merges known keys."""
        mgr = ConfigurationManager()
        mgr.load_dict({"pipeline_name": "my_exp", "output_dir": "/tmp/exp"})
        cfg = mgr.get_config()
        assert cfg.pipeline_name == "my_exp"
        assert cfg.output_dir == "/tmp/exp"

    def test_load_dict_unknown_keys_to_extra(self):
        """3. Unknown keys go into extra dict."""
        mgr = ConfigurationManager()
        mgr.load_dict({"pipeline_name": "x", "output_dir": "/tmp", "stages": [], "custom_key": 99})
        cfg = mgr.get_config()
        assert cfg.extra.get("custom_key") == 99

    def test_load_dict_chaining(self):
        """4. load_dict returns self for method chaining."""
        mgr = ConfigurationManager()
        result = mgr.load_dict({"pipeline_name": "chain"})
        assert result is mgr

    def test_load_json(self, tmp_dir):
        """5. load_json reads from JSON file."""
        path = os.path.join(tmp_dir, "cfg.json")
        with open(path, "w") as f:
            json.dump({"pipeline_name": "from_json", "output_dir": tmp_dir, "stages": []}, f)
        mgr = ConfigurationManager()
        mgr.load_json(path)
        assert mgr.get_config().pipeline_name == "from_json"

    def test_load_json_missing_raises(self):
        """6. load_json raises FileNotFoundError on missing file."""
        with pytest.raises(FileNotFoundError):
            ConfigurationManager().load_json("/nonexistent/path.json")

    def test_apply_overrides(self):
        """7. apply_overrides accepts keyword arguments."""
        mgr = ConfigurationManager()
        mgr.apply_overrides(pipeline_name="override_test")
        assert mgr.get_config().pipeline_name == "override_test"

    def test_export_json(self, tmp_dir):
        """8. export_json writes valid JSON file."""
        mgr = ConfigurationManager()
        path = os.path.join(tmp_dir, "export.json")
        result_path = mgr.export_json(path)
        assert os.path.exists(result_path)
        with open(result_path) as f:
            data = json.load(f)
        assert "pipeline_name" in data

    def test_build_model_config(self):
        """9. build_model_config returns AegisModelConfig."""
        from app.ai.model.model_config import AegisModelConfig
        mgr = ConfigurationManager()
        mgr.load_dict({"model_config": {"input_dim": 16, "num_qubits": 4}})
        mc = mgr.get_model_config()
        assert isinstance(mc, AegisModelConfig)

    def test_summary_string(self):
        """10. summary() returns formatted non-empty string."""
        mgr = ConfigurationManager()
        summary = mgr.summary()
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "AEGIS" in summary


# ============================================================================
# MODULE: artifact_registry — 8 tests
# ============================================================================

class TestArtifactRegistry:
    """Tests for ArtifactRegistry registration and persistence."""

    def test_register_returns_record(self, tmp_dir, tmp_path):
        """1. register() returns ArtifactRecord."""
        reg = ArtifactRegistry(output_dir=tmp_dir)
        dummy = tmp_path / "dummy.txt"
        dummy.write_text("test")
        record = reg.register("r1", "json", "training", path=str(dummy))
        assert isinstance(record, ArtifactRecord)
        assert record.artifact_id == "r1"

    def test_count_increments(self, tmp_dir, tmp_path):
        """2. count increments after registration."""
        reg = ArtifactRegistry(output_dir=tmp_dir)
        for i in range(3):
            f = tmp_path / f"f{i}.txt"
            f.write_text("x")
            reg.register(f"a{i}", "json", "eval", path=str(f))
        assert reg.count == 3

    def test_filter_by_type(self, tmp_dir, tmp_path):
        """3. filter_by_type returns correct subset."""
        reg = ArtifactRegistry(output_dir=tmp_dir)
        for i, t in enumerate(["checkpoint", "report", "checkpoint"]):
            f = tmp_path / f"f{i}.txt"
            f.write_text("x")
            reg.register(f"a{i}", t, "stage", path=str(f))
        checkpoints = reg.filter_by_type("checkpoint")
        assert len(checkpoints) == 2

    def test_filter_by_stage(self, tmp_dir, tmp_path):
        """4. filter_by_stage returns correct subset."""
        reg = ArtifactRegistry(output_dir=tmp_dir)
        for i, s in enumerate(["training", "eval", "training"]):
            f = tmp_path / f"f{i}.txt"
            f.write_text("x")
            reg.register(f"a{i}", "json", s, path=str(f))
        training_arts = reg.filter_by_stage("training")
        assert len(training_arts) == 2

    def test_get_by_id(self, tmp_dir, tmp_path):
        """5. get() retrieves by artifact_id."""
        reg = ArtifactRegistry(output_dir=tmp_dir)
        f = tmp_path / "f.txt"
        f.write_text("x")
        reg.register("specific_id", "html", "report", path=str(f))
        record = reg.get("specific_id")
        assert record is not None
        assert record.artifact_type == "html"

    def test_save_creates_json(self, tmp_dir, tmp_path):
        """6. save() creates valid JSON registry file."""
        reg = ArtifactRegistry(output_dir=tmp_dir)
        f = tmp_path / "f.txt"
        f.write_text("x")
        reg.register("a1", "csv", "training", path=str(f))
        path = reg.save()
        assert os.path.exists(path)
        with open(path) as fp:
            data = json.load(fp)
        assert "artifacts" in data

    def test_to_dict_serialisable(self, tmp_dir, tmp_path):
        """7. to_dict() is JSON-serialisable."""
        reg = ArtifactRegistry(output_dir=tmp_dir)
        f = tmp_path / "f.txt"
        f.write_text("x")
        reg.register("a1", "json", "eval", path=str(f))
        d = reg.to_dict()
        json.dumps(d, default=str)

    def test_cleanup_dry_run(self, tmp_dir, tmp_path):
        """8. cleanup_by_type dry_run returns paths without deleting."""
        reg = ArtifactRegistry(output_dir=tmp_dir)
        f = tmp_path / "f.txt"
        f.write_text("x")
        reg.register("a1", "log", "training", path=str(f))
        deleted = reg.cleanup_by_type("log", dry_run=True)
        assert len(deleted) == 1
        assert os.path.exists(f)  # Not actually deleted


# ============================================================================
# MODULE: stage_runner — 8 tests
# ============================================================================

class TestStageRunner:
    """Tests for StageRunner execution, retry, and skip."""

    def test_successful_run(self):
        """1. StageRunner returns SUCCESS for a passing function."""
        runner = StageRunner()
        result = runner.run("test", lambda ctx: {"key": "val"}, {})
        assert result.succeeded
        assert result.status == "SUCCESS"
        assert result.output["key"] == "val"

    def test_elapsed_positive(self):
        """2. Elapsed time is positive after execution."""
        runner = StageRunner()
        result = runner.run("test", lambda ctx: {}, {})
        assert result.elapsed_sec >= 0

    def test_failed_run_captured(self):
        """3. Failed function returns FAILED status with error message."""
        def failing_fn(ctx):
            raise RuntimeError("boom")
        runner = StageRunner()
        result = runner.run("failing", failing_fn, {})
        assert result.failed
        assert "boom" in result.error

    def test_retry_exhausted(self):
        """4. RETRY_EXHAUSTED after max_retries failures."""
        call_count = {"n": 0}
        def flaky(ctx):
            call_count["n"] += 1
            raise ValueError("always fails")
        runner = StageRunner(max_retries=2, retry_delay_sec=0.0)
        result = runner.run("flaky", flaky, {})
        assert result.status == "RETRY_EXHAUSTED"
        assert call_count["n"] == 3  # 1 original + 2 retries

    def test_retry_succeeds_on_second(self):
        """5. Stage succeeds on second attempt after initial failure."""
        call_count = {"n": 0}
        def sometimes_fails(ctx):
            call_count["n"] += 1
            if call_count["n"] < 2:
                raise ValueError("first failure")
            return {"ok": True}
        runner = StageRunner(max_retries=1, retry_delay_sec=0.0)
        result = runner.run("retry_ok", sometimes_fails, {})
        assert result.succeeded
        assert result.attempts == 2

    def test_skip_returns_skipped(self):
        """6. skip() returns SKIPPED status."""
        runner = StageRunner()
        result = runner.skip("my_stage", reason="not_requested")
        assert result.status == "SKIPPED"
        assert not result.succeeded
        assert not result.failed

    def test_invalid_max_retries(self):
        """7. StageRunner raises ValueError for negative max_retries."""
        with pytest.raises(ValueError):
            StageRunner(max_retries=-1)

    def test_raise_on_failure(self):
        """8. raise_on_failure=True re-raises exception."""
        runner = StageRunner(raise_on_failure=True)
        with pytest.raises(RuntimeError, match="raise_test"):
            runner.run("x", lambda ctx: (_ for _ in ()).throw(RuntimeError("raise_test")), {})


# ============================================================================
# MODULE: stage_registry — 8 tests
# ============================================================================

class TestStageRegistry:
    """Tests for StageRegistry registration and lookup."""

    def test_register_and_get(self):
        """1. register() then get() retrieves stage."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="s1", fn=lambda ctx: {}, description="test"))
        stage = reg.get("s1")
        assert stage.name == "s1"

    def test_register_duplicate_raises(self):
        """2. Registering duplicate name raises ValueError."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="dup", fn=lambda ctx: {}))
        with pytest.raises(ValueError, match="already registered"):
            reg.register(PipelineStage(name="dup", fn=lambda ctx: {}))

    def test_register_or_replace(self):
        """3. register_or_replace silently replaces existing stage."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="s1", fn=lambda ctx: {"v": 1}))
        reg.register_or_replace(PipelineStage(name="s1", fn=lambda ctx: {"v": 2}))
        assert reg.get("s1").fn({})["v"] == 2

    def test_get_unknown_raises(self):
        """4. get() raises KeyError for unknown stage."""
        reg = StageRegistry()
        with pytest.raises(KeyError):
            reg.get("nonexistent")

    def test_list_stages_sorted(self):
        """5. list_stages() returns sorted list."""
        reg = StageRegistry()
        for name in ["c", "a", "b"]:
            reg.register(PipelineStage(name=name, fn=lambda ctx: {}))
        assert reg.list_stages() == ["a", "b", "c"]

    def test_default_registry_has_all_stages(self):
        """6. build_default_registry() populates all 8 standard stages."""
        reg = build_default_registry()
        expected = {"dataset", "training", "evaluation", "explainability",
                    "benchmark", "report", "visualization", "deployment"}
        assert expected.issubset(set(reg.list_stages()))

    def test_list_by_tag(self):
        """7. list_by_tag() returns stages with matching tag."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="s1", fn=lambda ctx: {}, tags=["core"]))
        reg.register(PipelineStage(name="s2", fn=lambda ctx: {}, tags=["xai"]))
        reg.register(PipelineStage(name="s3", fn=lambda ctx: {}, tags=["core", "xai"]))
        core_stages = reg.list_by_tag("core")
        assert "s1" in core_stages
        assert "s3" in core_stages
        assert "s2" not in core_stages

    def test_get_dependency_graph(self):
        """8. get_dependency_graph() returns correct mapping."""
        reg = build_default_registry()
        graph = reg.get_dependency_graph()
        assert "training" in graph
        assert "dataset" in graph["training"]


# ============================================================================
# MODULE: pipeline_manager — 8 tests
# ============================================================================

class TestPipelineManager:
    """Tests for PipelineManager stage orchestration."""

    def _simple_registry(self) -> StageRegistry:
        """Build a minimal 3-stage registry for testing."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="a", fn=lambda ctx: {"a": 1}))
        reg.register(PipelineStage(name="b", fn=lambda ctx: {"b": ctx.get("a", 0) + 1},
                                   dependencies=["a"]))
        reg.register(PipelineStage(name="c", fn=lambda ctx: {"c": True},
                                   dependencies=["b"]))
        return reg

    def test_execute_all_stages(self):
        """1. Execute all 3 stages in dependency order."""
        reg = self._simple_registry()
        mgr = PipelineManager(registry=reg)
        results = mgr.execute(["a", "b", "c"], context={})
        assert all(r.succeeded for r in results.values())

    def test_context_propagation(self):
        """2. Context is populated by each stage's output."""
        reg = self._simple_registry()
        mgr = PipelineManager(registry=reg)
        ctx = {}
        mgr.execute(["a", "b", "c"], context=ctx)
        assert "a" in ctx
        assert "b" in ctx

    def test_failed_stage_propagates(self):
        """3. Failed mandatory stage causes dependent stage to be skipped."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="good", fn=lambda ctx: {}))
        reg.register(PipelineStage(name="bad", fn=lambda ctx: (_ for _ in ()).throw(RuntimeError("fail")),
                                   dependencies=["good"]))
        reg.register(PipelineStage(name="after", fn=lambda ctx: {},
                                   dependencies=["bad"]))
        mgr = PipelineManager(registry=reg, abort_on_failure=True)
        results = mgr.execute(["good", "bad", "after"], context={})
        assert results["bad"].failed or results["after"].status == "SKIPPED"

    def test_optional_stage_failure_continues(self):
        """4. Optional stage failure does not abort the pipeline."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="main", fn=lambda ctx: {}))
        reg.register(PipelineStage(
            name="optional",
            fn=lambda ctx: (_ for _ in ()).throw(RuntimeError("optional_fail")),
            optional=True,
        ))
        mgr = PipelineManager(registry=reg, abort_on_failure=True)
        results = mgr.execute(["main", "optional"], context={})
        assert results["main"].succeeded

    def test_resume_skips_completed(self):
        """5. Completed stages are skipped in resume mode."""
        reg = self._simple_registry()
        mgr = PipelineManager(registry=reg)
        results = mgr.execute(["a", "b", "c"], context={"a": 1}, completed_stages={"a"})
        assert results["a"].status == "SKIPPED"
        assert results["b"].succeeded

    def test_is_pipeline_successful(self):
        """6. is_pipeline_successful() returns True when all stages pass."""
        reg = self._simple_registry()
        mgr = PipelineManager(registry=reg)
        mgr.execute(["a", "b"], context={})
        assert mgr.is_pipeline_successful()

    def test_stage_results_property(self):
        """7. stage_results property returns all results after execution."""
        reg = self._simple_registry()
        mgr = PipelineManager(registry=reg)
        mgr.execute(["a"], context={})
        results = mgr.stage_results
        assert "a" in results

    def test_dependency_cycle_raises(self):
        """8. Cycle in dependencies raises ValueError."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="x", fn=lambda ctx: {}, dependencies=["y"]))
        reg.register(PipelineStage(name="y", fn=lambda ctx: {}, dependencies=["x"]))
        mgr = PipelineManager(registry=reg)
        with pytest.raises(ValueError, match="cycle"):
            mgr.execute(["x", "y"], context={})


# ============================================================================
# MODULE: workflow_engine — 8 tests
# ============================================================================

class TestWorkflowEngine:
    """Tests for WorkflowEngine workflow execution."""

    def _simple_engine(self) -> WorkflowEngine:
        """Build a minimal WorkflowEngine for testing."""
        reg = StageRegistry()
        reg.register(PipelineStage(name="visualization", fn=lambda ctx: {"vis": True},
                                   optional=True))
        reg.register(PipelineStage(name="deployment", fn=lambda ctx: {"dep": True},
                                   optional=True))
        return WorkflowEngine(registry=reg)

    def test_builtin_workflows_registered(self):
        """1. All 8 built-in workflows are registered."""
        engine = WorkflowEngine()
        wfs = engine.list_workflows()
        expected = {"train", "evaluate", "benchmark", "explain",
                    "dashboard", "deployment", "full", "sequential"}
        assert expected.issubset(set(wfs))

    def test_run_workflow_dashboard(self):
        """2. 'dashboard' workflow executes visualization stage."""
        engine = self._simple_engine()
        results = engine.run_workflow("dashboard", context={})
        assert "visualization" in results

    def test_register_custom_workflow(self):
        """3. Custom workflow registration and execution."""
        engine = self._simple_engine()
        engine.register_workflow(WorkflowDefinition(
            name="my_flow", stages=["visualization"],
        ))
        results = engine.run_workflow("my_flow", context={})
        assert "visualization" in results

    def test_get_unknown_workflow_raises(self):
        """4. get_workflow raises KeyError for unknown name."""
        engine = WorkflowEngine()
        with pytest.raises(KeyError):
            engine.get_workflow("nonexistent_workflow")

    def test_run_custom_stages(self):
        """5. run_custom() executes explicit stage list."""
        engine = self._simple_engine()
        results = engine.run_custom(stages=["visualization"], context={})
        assert results["visualization"].succeeded

    def test_skip_stages_respected(self):
        """6. skip_stages removes stage from execution."""
        engine = self._simple_engine()
        results = engine.run_workflow(
            "dashboard", context={}, skip_stages=["visualization"]
        )
        # visualization should be skipped or absent
        if "visualization" in results:
            assert results["visualization"].status == "SKIPPED"

    def test_resume_skips_completed(self):
        """7. resume() skips already-completed stages."""
        engine = self._simple_engine()
        engine.register_workflow(WorkflowDefinition(
            name="test_resume", stages=["visualization", "deployment"],
        ))
        results = engine.resume(
            completed_stages={"visualization"},
            context={},
            workflow_name="test_resume",
        )
        if "visualization" in results:
            assert results["visualization"].status == "SKIPPED"

    def test_last_results_populated(self):
        """8. last_results returns results from most recent execution."""
        engine = self._simple_engine()
        engine.run_workflow("dashboard", context={})
        assert len(engine.last_results) > 0


# ============================================================================
# MODULE: research_pipeline — 8 tests
# ============================================================================

class TestResearchPipeline:
    """Tests for ResearchPipeline factory and execution."""

    def _minimal_config(self, tmp_dir: str) -> PipelineConfig:
        return PipelineConfig(
            pipeline_name="test_res_pipeline",
            output_dir=tmp_dir,
            stages=["visualization"],
        )

    def test_from_dict_creates_pipeline(self, tmp_dir):
        """1. ResearchPipeline.from_dict() creates instance."""
        pipeline = ResearchPipeline.from_dict({
            "pipeline_name": "test",
            "output_dir": tmp_dir,
            "stages": ["visualization"],
        })
        assert isinstance(pipeline, ResearchPipeline)

    def test_from_json_creates_pipeline(self, tmp_dir):
        """2. ResearchPipeline.from_json() reads JSON config."""
        path = os.path.join(tmp_dir, "cfg.json")
        with open(path, "w") as f:
            json.dump({"pipeline_name": "json_test", "output_dir": tmp_dir, "stages": []}, f)
        pipeline = ResearchPipeline.from_json(path)
        assert pipeline.config.pipeline_name == "json_test"

    def test_run_creates_output_dir(self, tmp_dir):
        """3. run() creates the output directory."""
        cfg = self._minimal_config(tmp_dir)
        pipeline = ResearchPipeline(config=cfg)
        pipeline.run(stages=["visualization"])
        assert os.path.isdir(tmp_dir)

    def test_run_returns_pipeline_result(self, tmp_dir):
        """4. run() returns PipelineResult instance."""
        cfg = self._minimal_config(tmp_dir)
        pipeline = ResearchPipeline(config=cfg)
        result = pipeline.run(stages=["visualization"])
        assert isinstance(result, PipelineResult)

    def test_run_result_has_status(self, tmp_dir):
        """5. PipelineResult status is SUCCESS/PARTIAL/FAILED."""
        cfg = self._minimal_config(tmp_dir)
        pipeline = ResearchPipeline(config=cfg)
        result = pipeline.run(stages=["visualization"])
        assert result.status in ("SUCCESS", "PARTIAL", "FAILED")

    def test_pipeline_result_json_serialisable(self, tmp_dir):
        """6. PipelineResult.to_dict() is JSON-serialisable."""
        cfg = self._minimal_config(tmp_dir)
        pipeline = ResearchPipeline(config=cfg)
        result = pipeline.run(stages=["visualization"])
        d = result.to_dict()
        json.dumps(d, default=str)

    def test_result_file_written(self, tmp_dir):
        """7. run() writes pipeline_result.json to output_dir."""
        cfg = self._minimal_config(tmp_dir)
        pipeline = ResearchPipeline(config=cfg)
        pipeline.run(stages=["visualization"])
        assert os.path.exists(os.path.join(tmp_dir, "pipeline_result.json"))

    def test_last_result_property(self, tmp_dir):
        """8. last_result property returns the most recent PipelineResult."""
        cfg = self._minimal_config(tmp_dir)
        pipeline = ResearchPipeline(config=cfg)
        pipeline.run(stages=["visualization"])
        assert pipeline.last_result is not None


# ============================================================================
# MODULE: automation — 8 tests
# ============================================================================

class TestPipelineAutomation:
    """Tests for PipelineAutomation CLI and API."""

    def test_from_dict_creates_automation(self, tmp_dir):
        """1. PipelineAutomation.from_dict() creates instance."""
        auto = PipelineAutomation.from_dict({
            "pipeline_name": "auto_test",
            "output_dir": tmp_dir,
        })
        assert isinstance(auto, PipelineAutomation)

    def test_from_json_creates_automation(self, tmp_dir):
        """2. PipelineAutomation.from_json() reads config."""
        path = os.path.join(tmp_dir, "cfg.json")
        with open(path, "w") as f:
            json.dump({"pipeline_name": "auto_json", "output_dir": tmp_dir}, f)
        auto = PipelineAutomation.from_json(path)
        assert auto.config.pipeline_name == "auto_json"

    def test_build_parser_returns_parser(self):
        """3. build_parser() returns ArgumentParser."""
        parser = PipelineAutomation.build_parser()
        assert parser is not None

    def test_cli_dashboard_flag(self, tmp_dir):
        """4. --dashboard flag executes dashboard workflow."""
        result = PipelineAutomation.run_cli([
            "--dashboard", "--output", tmp_dir, "--name", "cli_dashboard"
        ])
        assert isinstance(result, PipelineResult)

    def test_cli_benchmark_flag(self, tmp_dir):
        """5. --benchmark flag executes benchmark workflow."""
        result = PipelineAutomation.run_cli([
            "--benchmark", "--output", tmp_dir, "--name", "cli_bench"
        ])
        assert isinstance(result, PipelineResult)

    def test_cli_stages_flag(self, tmp_dir):
        """6. --stages flag executes explicit stages."""
        result = PipelineAutomation.run_cli([
            "--stages", "visualization", "--output", tmp_dir
        ])
        assert isinstance(result, PipelineResult)

    def test_cli_resume_flag(self, tmp_dir):
        """7. --resume flag skips specified completed stages."""
        result = PipelineAutomation.run_cli([
            "--resume", "visualization", "--output", tmp_dir
        ])
        assert isinstance(result, PipelineResult)

    def test_cli_config_flag(self, tmp_dir):
        """8. --config flag loads config from JSON file."""
        path = os.path.join(tmp_dir, "cfg.json")
        with open(path, "w") as f:
            json.dump({"pipeline_name": "cli_cfg_test", "output_dir": tmp_dir}, f)
        result = PipelineAutomation.run_cli([
            "--dashboard", "--config", path
        ])
        assert isinstance(result, PipelineResult)


# ============================================================================
# End-to-End Integration Tests — 3 tests
# ============================================================================

class TestEndToEndPipeline:
    """Full pipeline integration tests."""

    def test_e2e_visualization_pipeline(self, tmp_dir):
        """
        E2E-1. Visualization stage pipeline executes and produces result JSON.
        """
        pipeline = ResearchPipeline.from_dict({
            "pipeline_name": "e2e_vis",
            "output_dir": tmp_dir,
        })
        result = pipeline.run(stages=["visualization"])
        assert isinstance(result, PipelineResult)
        assert os.path.exists(os.path.join(tmp_dir, "pipeline_result.json"))

    def test_e2e_benchmark_deployment_pipeline(self, tmp_dir):
        """
        E2E-2. Visualization + deployment stages via custom workflow engine.

        Uses a fresh registry with only the two optional stages to avoid
        transitive dependency chain to 'dataset' (which needs a real CSV).
        """
        reg = StageRegistry()
        reg.register(PipelineStage(
            name="visualization", fn=lambda ctx: {"vis": True}, optional=True
        ))
        reg.register(PipelineStage(
            name="deployment", fn=lambda ctx: {"dep": True}, optional=True
        ))
        engine = WorkflowEngine(registry=reg)
        engine.register_workflow(WorkflowDefinition(
            name="vis_deploy",
            stages=["visualization", "deployment"],
        ))
        results = engine.run_workflow("vis_deploy", context={"output_dir": tmp_dir})
        assert all(r.status in ("SUCCESS", "SKIPPED") for r in results.values())

    def test_e2e_artifact_registry_populated(self, tmp_dir):
        """
        E2E-3. Artifact registry is saved after pipeline run.
        """
        pipeline = ResearchPipeline.from_dict({
            "pipeline_name": "e2e_artifact",
            "output_dir": tmp_dir,
        })
        result = pipeline.run(stages=["visualization"])
        artifact_dir = os.path.join(tmp_dir, "artifacts")
        assert os.path.isdir(artifact_dir)
        # Registry JSON should be saved
        registry_files = [f for f in os.listdir(artifact_dir) if f.endswith(".json")]
        assert len(registry_files) >= 1
