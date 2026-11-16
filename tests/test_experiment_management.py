"""
Comprehensive Unit & Integration Tests for Task 6.7
— Experiment Tracking, Reproducibility & Research Artifact Management Framework.
"""

import os
import shutil
import tempfile
import pytest
import numpy as np
import torch

from app.research import (
    ExperimentManager,
    ExperimentTracker,
    EpochMetricsRecord,
    ExperimentRegistry,
    ExperimentRecord,
    MetadataCollector,
    EnvironmentSnapshot,
    ReproducibilityManager,
    ArtifactManager,
    VersionManager,
    SemanticVersion,
    ExperimentExporter,
    generate_experiment_id,
    get_timestamp_str,
    get_iso_timestamp,
    format_number,
    hash_file,
    hash_directory,
    ensure_dir,
    get_disk_usage_mb,
    safe_read_json,
    safe_write_json,
    safe_read_yaml,
    safe_write_yaml,
    validate_artifact_directory,
)
from app.publication import PublicationManager
from app.evaluation import EvaluationEngine
from app.ai.model.aegis_quantum_ai import AegisQuantumAI


@pytest.fixture
def tmp_exp_dir(tmp_path):
    d = str(tmp_path / "experiments_workspace")
    os.makedirs(d, exist_ok=True)
    return d


# ============================================================================
# 1. RESEARCH UTILITIES TESTS
# ============================================================================

class TestResearchUtils:
    """Tests for research utility functions."""

    def test_generate_experiment_id_variants(self):
        assert generate_experiment_id("EXP", 1) == "EXP_0001"
        assert generate_experiment_id("EXP", 42) == "EXP_0042"
        assert generate_experiment_id("TEST", 10, padding=2) == "TEST_10"
        assert generate_experiment_id("EXP", 9999) == "EXP_9999"

    def test_timestamp_helpers(self):
        t_str = get_timestamp_str()
        iso_str = get_iso_timestamp()
        assert len(t_str) > 0
        assert "T" in iso_str or "-" in iso_str

    def test_format_number_utility(self):
        assert format_number(100) == "100"
        assert format_number(0.98765, precision=4) == "0.9877"
        assert "e-" in format_number(0.000005, scientific=True)

    def test_file_and_directory_hashing(self, tmp_path):
        f_path = str(tmp_path / "test.txt")
        with open(f_path, "w", encoding="utf-8") as f:
            f.write("Aegis Quantum AI Determinism Test")

        h1 = hash_file(f_path)
        h2 = hash_file(f_path)
        assert h1 == h2 and len(h1) == 64

        d_hash = hash_directory(str(tmp_path))
        assert len(d_hash) == 64

    def test_safe_read_write_json_and_yaml(self, tmp_path):
        json_path = str(tmp_path / "data.json")
        yaml_path = str(tmp_path / "data.yaml")
        data = {"key": "value", "score": 0.95}

        safe_write_json(data, json_path)
        safe_write_yaml(data, yaml_path)

        assert safe_read_json(json_path)["score"] == 0.95
        assert safe_read_yaml(yaml_path)["key"] == "value"

    def test_safe_read_invalid_path_returns_default(self, tmp_path):
        res_j = safe_read_json(str(tmp_path / "nonexistent.json"), default={"fallback": True})
        res_y = safe_read_yaml(str(tmp_path / "nonexistent.yaml"), default={"fallback": True})
        assert res_j["fallback"] is True
        assert res_y["fallback"] is True

    def test_disk_usage_and_directory_validation(self, tmp_path):
        d_path = str(tmp_path / "test_dir")
        ensure_dir(d_path)
        f_path = os.path.join(d_path, "file.bin")
        with open(f_path, "wb") as f:
            f.write(b"0" * 1024 * 1024)

        usage_mb = get_disk_usage_mb(d_path)
        assert usage_mb >= 1.0

        val = validate_artifact_directory(d_path, required_subdirs=["checkpoints"])
        assert val["directory_exists"] is True


# ============================================================================
# 2. METADATA COLLECTOR TESTS
# ============================================================================

class TestMetadataCollector:
    """Tests for MetadataCollector."""

    def test_collect_metadata_all_fields(self):
        meta = MetadataCollector.collect_metadata(experiment_name="Unit_Test")
        assert meta["experiment_name"] == "Unit_Test"
        assert "python_version" in meta
        assert "torch_version" in meta
        assert "operating_system" in meta
        assert "hostname" in meta
        assert "username" in meta
        assert "git" in meta

    def test_git_info(self):
        git_meta = MetadataCollector.get_git_info()
        assert "git_commit" in git_meta
        assert "git_branch" in git_meta
        assert "git_remote" in git_meta
        assert "is_dirty" in git_meta

    def test_pennylane_version_check(self):
        ver = MetadataCollector.get_pennylane_version()
        assert isinstance(ver, str)


# ============================================================================
# 3. ENVIRONMENT SNAPSHOT TESTS
# ============================================================================

class TestEnvironmentSnapshot:
    """Tests for EnvironmentSnapshot exporter."""

    def test_export_snapshot_files(self, tmp_path):
        out_dir = str(tmp_path / "env_snap")
        paths = EnvironmentSnapshot.export_snapshot(out_dir)

        assert os.path.exists(paths["pip_freeze"])
        assert os.path.exists(paths["requirements"])
        assert os.path.exists(paths["conda_env"])
        assert os.path.exists(paths["system_info"])

        with open(paths["pip_freeze"], "r", encoding="utf-8") as f:
            content = f.read()
            assert len(content) > 0


# ============================================================================
# 4. REPRODUCIBILITY MANAGER TESTS
# ============================================================================

class TestReproducibilityManager:
    """Tests for ReproducibilityManager."""

    def test_set_seed_and_get_state(self):
        mgr = ReproducibilityManager(seed=123)
        state = mgr.get_seed_state()
        assert state["python_seed"] == 123
        assert state["numpy_seed"] == 123
        assert state["deterministic_enabled"] is True

    def test_reload_seed(self):
        mgr = ReproducibilityManager(seed=100)
        state1 = mgr.get_seed_state()

        mgr.reload_seed(seed=200)
        state2 = mgr.get_seed_state()

        assert state1["python_seed"] == 100
        assert state2["python_seed"] == 200

    def test_verify_deterministic_execution(self):
        is_det = ReproducibilityManager.verify_deterministic_execution(seed=999)
        assert is_det is True


# ============================================================================
# 5. ARTIFACT MANAGER TESTS
# ============================================================================

class TestArtifactManager:
    """Tests for ArtifactManager folder structure and operations."""

    def test_initialize_and_validate_structure(self, tmp_exp_dir):
        mgr = ArtifactManager(base_dir=tmp_exp_dir)
        paths = mgr.initialize_experiment_structure("EXP_0001")

        assert os.path.exists(paths["checkpoints"])
        assert os.path.exists(paths["figures"])
        assert os.path.exists(paths["publication"])

        val = mgr.validate_experiment_artifacts("EXP_0001")
        assert val["valid"] is True

    def test_zip_restore_clone_delete(self, tmp_exp_dir):
        mgr = ArtifactManager(base_dir=tmp_exp_dir)
        mgr.initialize_experiment_structure("EXP_0001")

        zip_path = mgr.zip_experiment("EXP_0001")
        assert os.path.exists(zip_path)

        clone_dir = mgr.clone_experiment("EXP_0001", "EXP_0002")
        assert os.path.exists(clone_dir)

        del_res = mgr.delete_experiment("EXP_0001")
        assert del_res is True
        assert not os.path.exists(mgr.get_experiment_dir("EXP_0001"))

    def test_restore_experiment_from_zip(self, tmp_exp_dir):
        mgr = ArtifactManager(base_dir=tmp_exp_dir)
        mgr.initialize_experiment_structure("EXP_0003")
        zip_path = mgr.zip_experiment("EXP_0003")

        restored_dir = mgr.restore_experiment(zip_path, exp_id="EXP_RESTORED")
        assert os.path.exists(restored_dir)


# ============================================================================
# 6. VERSION MANAGER TESTS
# ============================================================================

class TestVersionManager:
    """Tests for VersionManager semantic versioning."""

    def test_semantic_version_parsing_and_bumping(self):
        v = SemanticVersion.parse("v1.2.3")
        assert v.major == 1 and v.minor == 2 and v.patch == 3

        v.bump_patch()
        assert v.to_string() == "v1.2.4"

        v.bump_minor()
        assert v.to_string() == "v1.3.0"

        v.bump_major()
        assert v.to_string() == "v2.0.0"

    def test_version_manager_components(self):
        vm = VersionManager(dataset_version="v2.1.0")
        assert vm.get_version("dataset") == "v2.1.0"

        new_v = vm.bump_component_version("model", level="minor")
        assert new_v == "v1.1.0"

        all_v = vm.get_all_versions()
        assert "model_version" in all_v


# ============================================================================
# 7. EXPERIMENT REGISTRY TESTS
# ============================================================================

class TestExperimentRegistry:
    """Tests for ExperimentRegistry persistent index."""

    def test_registry_workflow(self, tmp_path):
        reg_file = str(tmp_path / "experiments.json")
        reg = ExperimentRegistry(registry_file=reg_file)

        rec = ExperimentRecord(
            experiment_id="EXP_0001",
            name="Baseline_Test",
            status="CREATED",
            tags=["baseline"],
        )
        reg.register_experiment(rec)

        assert reg.get_experiment("EXP_0001") is not None
        reg.update_experiment_status("EXP_0001", "COMPLETED", metrics={"accuracy": 0.94})

        updated = reg.get_experiment("EXP_0001")
        assert updated.status == "COMPLETED"
        assert updated.metrics["accuracy"] == 0.94

    def test_registry_filtering(self, tmp_path):
        reg_file = str(tmp_path / "experiments.json")
        reg = ExperimentRegistry(registry_file=reg_file)

        reg.register_experiment(ExperimentRecord(experiment_id="EXP_1", status="COMPLETED", tags=["a"]))
        reg.register_experiment(ExperimentRecord(experiment_id="EXP_2", status="RUNNING", tags=["b"]))

        completed = reg.list_experiments(status_filter="COMPLETED")
        assert len(completed) == 1 and completed[0].experiment_id == "EXP_1"

        tagged_b = reg.list_experiments(tag_filter="b")
        assert len(tagged_b) == 1 and tagged_b[0].experiment_id == "EXP_2"


# ============================================================================
# 8. EXPERIMENT TRACKER TESTS
# ============================================================================

class TestExperimentTracker:
    """Tests for ExperimentTracker."""

    def test_log_config_and_epoch(self, tmp_path):
        m_dir = str(tmp_path / "metrics_dir")
        tracker = ExperimentTracker(metrics_dir=m_dir)

        tracker.log_config(optimizer="AdamW", batch_size=64)
        rec = tracker.log_epoch(
            epoch=1,
            train_loss=0.5,
            val_loss=0.4,
            accuracy=0.92,
            f1=0.91,
            learning_rate=0.001,
        )

        assert rec.epoch == 1
        summary = tracker.get_summary_metrics()
        assert summary["best_accuracy"] == 0.92
        assert os.path.exists(os.path.join(m_dir, "epoch_metrics.json"))

    def test_tracker_multiple_epochs(self, tmp_path):
        m_dir = str(tmp_path / "metrics_multi")
        tracker = ExperimentTracker(metrics_dir=m_dir)

        tracker.log_epoch(1, 0.8, 0.7, accuracy=0.80)
        tracker.log_epoch(2, 0.5, 0.4, accuracy=0.90)
        tracker.log_epoch(3, 0.3, 0.2, accuracy=0.95)

        summary = tracker.get_summary_metrics()
        assert summary["best_val_loss"] == 0.2
        assert summary["best_accuracy"] == 0.95


# ============================================================================
# 9. MASTER EXPERIMENT MANAGER & EXPORTER INTEGRATION TESTS
# ============================================================================

class TestExperimentManagerIntegration:
    """Master Integration tests for ExperimentManager and Exporter."""

    def test_full_experiment_lifecycle(self, tmp_exp_dir):
        mgr = ExperimentManager(base_dir=tmp_exp_dir, seed=42)

        exp_id = mgr.create_experiment(
            name="Full_Lifecycle_Test",
            config={"lr": 0.001, "batch_size": 32},
            tags=["integration"],
        )
        assert exp_id == "EXP_0001"

        mgr.start_experiment(exp_id)
        mgr.tracker.log_epoch(epoch=1, train_loss=0.6, val_loss=0.5, accuracy=0.88)
        mgr.tracker.log_epoch(epoch=2, train_loss=0.4, val_loss=0.3, accuracy=0.94)

        mgr.finish_experiment(exp_id)
        rec = mgr.registry.get_experiment(exp_id)
        assert rec.status == "COMPLETED"
        assert rec.metrics["best_accuracy"] == 0.94

        dup_id = mgr.duplicate_experiment(exp_id, new_name="Cloned_Lifecycle")
        assert dup_id == "EXP_0002"

        comp = mgr.compare_experiments([exp_id, dup_id])
        assert exp_id in comp and dup_id in comp

        zip_path = mgr.archive_experiment(exp_id)
        assert os.path.exists(zip_path)

    def test_experiment_exporter_all_formats(self, tmp_path):
        dummy_rec = {
            "experiment_id": "EXP_0001",
            "name": "Export_Test",
            "status": "COMPLETED",
            "model_version": "v1.0.0",
            "metrics": {"accuracy": 0.95, "f1_macro": 0.94},
        }

        j_path = str(tmp_path / "exp.json")
        y_path = str(tmp_path / "exp.yaml")
        m_path = str(tmp_path / "exp.md")
        c_path = str(tmp_path / "exp.csv")
        h_path = str(tmp_path / "exp.html")

        ExperimentExporter.export_to_json(dummy_rec, j_path)
        ExperimentExporter.export_to_yaml(dummy_rec, y_path)
        ExperimentExporter.export_to_markdown(dummy_rec, m_path)
        ExperimentExporter.export_to_csv(dummy_rec, c_path)
        ExperimentExporter.export_to_html(dummy_rec, h_path)

        assert os.path.exists(j_path)
        assert os.path.exists(y_path)
        assert os.path.exists(m_path)
        assert os.path.exists(c_path)
        assert os.path.exists(h_path)

    def test_publication_and_evaluation_integration(self, tmp_exp_dir):
        mgr = ExperimentManager(base_dir=tmp_exp_dir, seed=42)
        exp_id = mgr.create_experiment("Publication_Integration_Test")

        # Model & Evaluation
        model = AegisQuantumAI(input_dim=40, num_classes=5)
        feats = torch.randn(20, 40)
        targets = torch.randint(0, 5, size=(20,))
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(feats, targets), batch_size=10)

        eval_engine = EvaluationEngine(device="cpu")
        eval_res = eval_engine.evaluate_model(model, loader, output_dir=os.path.join(tmp_exp_dir, exp_id, "reports"))

        # Publication Manager
        pub_mgr = PublicationManager(output_dir=os.path.join(tmp_exp_dir, exp_id, "publication"), dpi=150)
        pub_pkg = pub_mgr.generate_publication_package(
            experiment_summary={"evaluation_results": {"metrics": eval_res.metrics}}
        )

        mgr.finish_experiment(exp_id, metrics=eval_res.metrics)
        rec = mgr.registry.get_experiment(exp_id)

        assert rec.status == "COMPLETED"
        assert "accuracy" in rec.metrics
