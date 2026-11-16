"""
Tests for Final Dataset & Experimental Configuration Freeze (Task 9.1).
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import yaml

from app.experiments.final_config_validator import FinalConfigValidator
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig
from app.training.config.training_config import TrainingConfig


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_final_experiment_yaml_exists():
    yaml_path = PROJECT_ROOT / "configs" / "final_experiment.yaml"
    assert yaml_path.exists(), "configs/final_experiment.yaml must exist."


def test_final_experiment_yaml_parses():
    yaml_path = PROJECT_ROOT / "configs" / "final_experiment.yaml"
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert isinstance(cfg, dict)
    assert "experiment" in cfg
    assert "model" in cfg
    assert "training" in cfg
    assert "dataset" in cfg
    assert "reproducibility" in cfg


def test_model_config_matches_aegis_model():
    yaml_path = PROJECT_ROOT / "configs" / "final_experiment.yaml"
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    m_cfg = cfg["model"]
    base_cfg = AegisModelConfig.from_preset("base")
    
    assert m_cfg["input_dim"] == base_cfg.input_dim
    assert m_cfg["embedding_dim"] == base_cfg.embedding_dim
    assert m_cfg["num_qubits"] == base_cfg.num_qubits
    assert m_cfg["num_classes"] == base_cfg.num_classes


def test_training_config_matches_engine():
    yaml_path = PROJECT_ROOT / "configs" / "final_experiment.yaml"
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    t_cfg = cfg["training"]
    default_t = TrainingConfig()
    
    assert t_cfg["optimizer"].lower() == default_t.optimizer.lower()
    assert t_cfg["learning_rate"] == default_t.learning_rate


def test_dataset_profile_json_exists_and_valid():
    profile_path = PROJECT_ROOT / "experiments" / "final" / "dataset_profile.json"
    assert profile_path.exists()
    with open(profile_path, "r", encoding="utf-8") as f:
        profile = json.load(f)
    assert "dataset" in profile
    assert "split" in profile
    assert "data_leakage_audit" in profile


def test_reproducibility_manifest_checksums():
    manifest_path = PROJECT_ROOT / "experiments" / "final" / "reproducibility_manifest.json"
    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert "checksums" in manifest
    assert "configs/final_experiment.yaml" in manifest["checksums"]


def test_environment_snapshot_exists():
    env_path = PROJECT_ROOT / "experiments" / "final" / "environment.txt"
    assert env_path.exists()


def test_requirements_freeze_exists():
    req_path = PROJECT_ROOT / "experiments" / "final" / "requirements-freeze.txt"
    assert req_path.exists()


def test_config_validator_passes():
    val = FinalConfigValidator(root_dir=str(PROJECT_ROOT))
    passed, results = val.validate()
    assert passed, f"Configuration validator failed: {results}"
