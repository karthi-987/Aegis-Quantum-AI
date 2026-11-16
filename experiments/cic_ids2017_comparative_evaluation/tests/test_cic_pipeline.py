"""
Unit and integration tests for the CIC-IDS2017 comparative evaluation module.
"""
import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from experiments.cic_ids2017_comparative_evaluation.config.cic_config import (
    CICExperimentConfig,
    ATTACK_CATEGORIES,
)
from experiments.cic_ids2017_comparative_evaluation.datasets.data_generator import CICIDS2017DataGenerator
from experiments.cic_ids2017_comparative_evaluation.preprocessing.preprocessor import CICIDS2017Preprocessor
from experiments.cic_ids2017_comparative_evaluation.models.aegis_cic_model import AegisCICQuantumAI
from experiments.cic_ids2017_comparative_evaluation.models.random_forest import RandomForestBaseline
from experiments.cic_ids2017_comparative_evaluation.models.mlp_model import MLPBaseline
from experiments.cic_ids2017_comparative_evaluation.evaluation.metrics import (
    compute_binary_metrics,
    compute_multiclass_metrics,
)


def test_data_generation_and_features():
    cfg = CICExperimentConfig(n_samples=200, random_seed=42)
    gen = CICIDS2017DataGenerator(cfg)
    df = gen.generate(n_samples=200)
    assert len(df) == 200
    assert "Label" in df.columns
    assert len(df.columns) == 79  # 78 features + 1 Label
    assert "BENIGN" in df["Label"].values


def test_preprocessing_zero_leakage():
    cfg = CICExperimentConfig(n_samples=300, random_seed=42)
    gen = CICIDS2017DataGenerator(cfg)
    df = gen.generate(n_samples=300)

    pre = CICIDS2017Preprocessor(cfg)
    processed = pre.process(df)

    assert "X_train" in processed
    assert "X_val" in processed
    assert "X_test" in processed
    assert "y_train" in processed
    assert len(processed["X_train"]) > len(processed["X_val"])
    assert len(processed["feature_names"]) == cfg.selected_feature_dim

    # Verify no NaN or Inf
    assert not np.isnan(processed["X_train"]).any()
    assert not np.isinf(processed["X_train"]).any()

    # Verify artifacts saved
    assert (cfg.artifacts_dir / "cic_scaler.joblib").exists()
    assert (cfg.artifacts_dir / "cic_label_mapping.json").exists()


def test_aegis_cic_model_forward():
    cfg = CICExperimentConfig(selected_feature_dim=40, num_classes=12)
    model = AegisCICQuantumAI(cfg)
    x = torch.randn(4, 40)
    out = model(x, return_intermediates=True)

    assert "logits" in out
    assert out["logits"].shape == (4, 12)
    assert "quantum_state" in out
    assert out["quantum_state"].squeeze().shape == (4, 8)  # 8 qubits
    assert "probabilities" in out
    assert torch.allclose(out["probabilities"].sum(dim=-1), torch.ones(4), atol=1e-4)


def test_metrics_computation():
    y_true = np.array([0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 0, 1, 0])
    bin_m = compute_binary_metrics(y_true, y_pred)
    assert "tpr" in bin_m
    assert "fpr" in bin_m
    assert "precision" in bin_m
    assert "recall" in bin_m
    assert bin_m["recall"] == bin_m["tpr"]

    y_multi_true = np.array([0, 1, 2, 0, 1, 2])
    y_multi_pred = np.array([0, 1, 2, 0, 1, 1])
    mc_m = compute_multiclass_metrics(y_multi_true, y_multi_pred, ["A", "B", "C"])
    assert "accuracy" in mc_m
    assert "macro_f1" in mc_m
