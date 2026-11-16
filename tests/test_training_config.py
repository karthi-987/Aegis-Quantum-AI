"""
Comprehensive Unit Tests for Task 4.1 — Training Configuration & Experiment Management System.
"""

import os
import tempfile
import pytest
import torch
import numpy as np

from app.training.config.training_config import TrainingConfig
from app.training.config.experiment_config import ExperimentConfig
from app.training.config.device_manager import DeviceManager
from app.training.config.seed_manager import SeedManager
from app.training.config.config_loader import ConfigLoader
from app.training.config.experiment_manager import ExperimentManager
from app.ai.model.model_config import AegisModelConfig


def test_training_config_defaults_and_validation():
    """
    1. Test: Verifies creation of TrainingConfig with intelligent default values and successful validation.
    """
    config = TrainingConfig()
    assert config is not None
    assert config.epochs == 50
    assert config.learning_rate == 0.001
    assert config.batch_size == 32
    assert config.train_split == 0.7
    assert config.optimizer == "adamw"


def test_json_serialization_roundtrip():
    """
    2. Test: Verifies JSON serialization to file and deserialization back to TrainingConfig.
    """
    config = TrainingConfig(epochs=100, learning_rate=0.0005, optimizer="adam")

    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = os.path.join(tmpdir, "train_config.json")
        ConfigLoader.save_json(config, json_path)

        assert os.path.exists(json_path)

        loaded_config = ConfigLoader.load_json(json_path)
        assert loaded_config.epochs == 100
        assert loaded_config.learning_rate == 0.0005
        assert loaded_config.optimizer == "adam"


def test_yaml_serialization_roundtrip():
    """
    3. Test: Verifies YAML serialization to file and deserialization back to TrainingConfig.
    """
    config = TrainingConfig(epochs=20, learning_rate=0.002, scheduler="cosine")

    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = os.path.join(tmpdir, "train_config.yaml")
        ConfigLoader.save_yaml(config, yaml_path)

        assert os.path.exists(yaml_path)

        loaded_config = ConfigLoader.load_yaml(yaml_path)
        assert loaded_config.epochs == 20
        assert loaded_config.learning_rate == 0.002
        assert loaded_config.scheduler == "cosine"


def test_config_validation_rules():
    """
    4. Test: Verifies split ratios sum validation, positive numbers, and allowed option checks.
    """
    # Split ratio mismatch (0.8 + 0.15 + 0.15 = 1.1)
    with pytest.raises(ValueError, match="Split ratios"):
        TrainingConfig(train_split=0.8, validation_split=0.15, test_split=0.15)

    # Non-positive epochs
    with pytest.raises(ValueError, match="epochs must be a positive integer"):
        TrainingConfig(epochs=0)

    # Non-positive learning rate
    with pytest.raises(ValueError, match="learning_rate must be greater than 0"):
        TrainingConfig(learning_rate=-0.01)

    # Unsupported optimizer
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        TrainingConfig(optimizer="invalid_opt")

    # Unsupported scheduler
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        TrainingConfig(scheduler="invalid_sched")

    # Unsupported loss
    with pytest.raises(ValueError, match="Unsupported loss_function"):
        TrainingConfig(loss_function="invalid_loss")


def test_seed_manager_reproducibility():
    """
    5. Test: Verifies SeedManager sets seeds across random, numpy, and torch.
    """
    meta = SeedManager.set_seed(42, deterministic=True)

    assert meta["seed"] == 42
    assert meta["python_seeded"] is True
    assert meta["numpy_seeded"] is True
    assert meta["torch_seeded"] is True
    assert meta["deterministic_mode"] is True

    # Generate random numbers
    val_np_1 = np.random.rand(5)
    val_torch_1 = torch.randn(5)

    # Re-seed
    SeedManager.set_seed(42, deterministic=True)
    val_np_2 = np.random.rand(5)
    val_torch_2 = torch.randn(5)

    assert np.allclose(val_np_1, val_np_2)
    assert torch.allclose(val_torch_1, val_torch_2)


def test_device_manager_detection():
    """
    6. Test: Verifies DeviceManager hardware detection for CPU/CUDA.
    """
    info = DeviceManager.get_device_info(device_preference="cpu")
    assert info["device_type"] == "cpu"
    assert info["device_name"] == "cpu"

    torch_dev = DeviceManager.get_torch_device("cpu")
    assert isinstance(torch_dev, torch.device)
    assert torch_dev.type == "cpu"


def test_experiment_manager_directory_creation():
    """
    7. Test: Verifies ExperimentManager creates unique ID and all required subdirectories.
    """
    config = TrainingConfig(experiment_name="unit_test_exp")
    model_config = AegisModelConfig()

    with tempfile.TemporaryDirectory() as tmpdir:
        exp_mgr = ExperimentManager(base_dir=tmpdir, experiment_name="unit_test_exp")
        paths = exp_mgr.setup_experiment(config, model_config)

        assert exp_mgr.experiment_id.startswith("EXP_")
        for key in ["root", "checkpoints", "logs", "plots", "configs", "predictions", "metrics", "reports"]:
            assert key in paths
            assert os.path.exists(paths[key])

        # Verify saved files
        assert os.path.exists(os.path.join(paths["configs"], "training_config.json"))
        assert os.path.exists(os.path.join(paths["configs"], "model_config.json"))
        assert os.path.exists(os.path.join(paths["configs"], "system_info.json"))
        assert os.path.exists(os.path.join(paths["configs"], "experiment_meta.json"))


def test_config_hash_generation():
    """
    8. Test: Verifies ConfigLoader generates 64-character SHA256 configuration hash.
    """
    c1 = TrainingConfig(seed=42)
    c2 = TrainingConfig(seed=42)
    c3 = TrainingConfig(seed=99)

    hash1 = ConfigLoader.generate_config_hash(c1)
    hash2 = ConfigLoader.generate_config_hash(c2)
    hash3 = ConfigLoader.generate_config_hash(c3)

    assert len(hash1) == 64
    assert hash1 == hash2
    assert hash1 != hash3


def test_config_comparison():
    """
    9. Test: Verifies ConfigLoader compares two configs and detects parameter differences.
    """
    c1 = TrainingConfig(learning_rate=0.001, epochs=50)
    c2 = TrainingConfig(learning_rate=0.0005, epochs=50)

    diffs = ConfigLoader.compare_configs(c1, c2)

    assert "learning_rate" in diffs
    assert diffs["learning_rate"] == (0.001, 0.0005)
    assert "epochs" not in diffs


def test_system_metadata_generation():
    """
    10. Test: Verifies ExperimentManager system metadata contains software environment info.
    """
    config = TrainingConfig()
    exp_mgr = ExperimentManager()
    sys_meta = exp_mgr.get_system_metadata(config)

    assert "python_version" in sys_meta
    assert "pytorch_version" in sys_meta
    assert "pennylane_version" in sys_meta
    assert "operating_system" in sys_meta
    assert "hardware_device" in sys_meta


def test_summary_ascii_report():
    """
    11. Test: Verifies TrainingConfig summary() returns formatted ASCII report.
    """
    config = TrainingConfig(experiment_name="ascii_test")
    summary = config.summary()

    assert "AEGIS QUANTUM AI TRAINING CONFIG" in summary
    assert "ascii_test" in summary
    assert "ADAMW" in summary
    assert "70.0%" in summary


def test_update_config_overrides():
    """
    12. Test: Verifies ConfigLoader update_config creates updated validated config.
    """
    orig = TrainingConfig(batch_size=32, epochs=50)
    updated = ConfigLoader.update_config(orig, {"epochs": 100, "batch_size": 64})

    assert updated.epochs == 100
    assert updated.batch_size == 64
    assert orig.epochs == 50  # Original unchanged


def test_experiment_config_wrapping():
    """
    13. Test: Verifies ExperimentConfig wraps TrainingConfig and AegisModelConfig.
    """
    exp_config = ExperimentConfig(
        training_config=TrainingConfig(epochs=30),
        model_config=AegisModelConfig(num_qubits=6),
    )

    d = exp_config.to_dict()
    assert d["training_config"]["epochs"] == 30
    assert d["model_config"]["num_qubits"] == 6

    reconstructed = ExperimentConfig.from_dict(d)
    assert reconstructed.training_config.epochs == 30
    assert reconstructed.model_config.num_qubits == 6


def test_invalid_overrides_validation():
    """
    14. Test: Verifies updating config with invalid parameters raises ValueError.
    """
    orig = TrainingConfig()
    with pytest.raises(ValueError, match="epochs must be a positive integer"):
        ConfigLoader.update_config(orig, {"epochs": -5})


def test_seed_deterministic_flag_behavior():
    """
    15. Test: Verifies CUDNN deterministic mode flag in SeedManager.
    """
    meta = SeedManager.set_seed(123, deterministic=True)
    assert torch.backends.cudnn.deterministic is True
    assert meta["deterministic_mode"] is True
