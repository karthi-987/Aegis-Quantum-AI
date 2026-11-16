"""
Comprehensive PyTorch Unit & Integration Tests for Task 4.2 — Dataset Loader & Data Pipeline Integration.
"""

import os
import tempfile
import pytest
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from app.training.config.training_config import TrainingConfig
from app.training.data.dataset import AegisDataset
from app.training.data.dataloader import create_dataloader, create_training_dataloaders
from app.training.data.transforms import ToTensorTransform, NormalizeTransform, ComposeTransforms
from app.training.data.sampler import BalancedSamplerFactory
from app.training.data.dataset_statistics import DatasetStatisticsCalculator
from app.training.data.data_pipeline import AegisDataPipeline
from app.ai.model.aegis_quantum_ai import AegisQuantumAI


@pytest.fixture
def dummy_csv_files(tmp_path):
    """Fixture creating synthetic train.csv, val.csv, and test.csv files."""
    num_samples = 100
    num_features = 40
    num_classes = 5

    np.random.seed(42)

    def generate_df(samples):
        feats = np.random.randn(samples, num_features).astype(np.float32)
        labels = np.random.randint(0, num_classes, size=samples)
        col_names = [f"feature_{i}" for i in range(num_features)]
        df = pd.DataFrame(feats, columns=col_names)
        df["label"] = labels
        return df

    train_df = generate_df(num_samples)
    val_df = generate_df(30)
    test_df = generate_df(30)

    dataset_dir = tmp_path / "processed_dataset"
    dataset_dir.mkdir()

    train_path = dataset_dir / "train.csv"
    val_path = dataset_dir / "val.csv"
    test_path = dataset_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    return str(dataset_dir), str(train_path), str(val_path), str(test_path)


def test_aegis_dataset_loading_contract(dummy_csv_files):
    """
    1. Test: Verifies AegisDataset loads synthetic CSV file and fulfills __len__ and __getitem__ contracts.
    """
    _, train_path, _, _ = dummy_csv_files
    dataset = AegisDataset(train_path, target_column="label")

    assert len(dataset) == 100
    assert dataset.num_features == 40
    assert dataset.num_classes == 5

    feats, label, meta = dataset[0]
    assert feats.shape == (40,)
    assert isinstance(feats, torch.Tensor)
    assert isinstance(label, torch.Tensor)
    assert meta["sample_index"] == 0


def test_dataset_feature_and_label_tensor_shapes(dummy_csv_files):
    """
    2. Test: Verifies feature tensor shape (40,) and label tensor shape () for individual items.
    """
    _, train_path, _, _ = dummy_csv_files
    dataset = AegisDataset(train_path, target_column="label")

    for i in range(5):
        f, l, _ = dataset[i]
        assert f.shape == (40,)
        assert l.dim() == 0


def test_train_dataloader_batch_iteration(dummy_csv_files):
    """
    3. Test: Verifies train DataLoader batch iteration and mini-batch tensor shapes (16, 40).
    """
    _, train_path, _, _ = dummy_csv_files
    dataset = AegisDataset(train_path, target_column="label")
    loader = create_dataloader(dataset, batch_size=16, shuffle=True, seed=42)

    feats_batch, labels_batch, _ = next(iter(loader))
    assert feats_batch.shape == (16, 40)
    assert labels_batch.shape == (16,)


def test_validation_and_test_dataloaders(dummy_csv_files):
    """
    4. Test: Verifies validation and test DataLoader creation and batch iteration.
    """
    dataset_dir, _, _, _ = dummy_csv_files
    config = TrainingConfig(dataset_path=dataset_dir, batch_size=10)
    pipeline = AegisDataPipeline(config, target_column="label")

    train_loader, val_loader, test_loader, meta = pipeline.setup_pipeline()

    assert len(val_loader.dataset) == 30
    assert len(test_loader.dataset) == 30

    v_feats, v_labels, _ = next(iter(val_loader))
    t_feats, t_labels, _ = next(iter(test_loader))

    assert v_feats.shape == (10, 40)
    assert t_feats.shape == (10, 40)


def test_dataset_statistics_calculation(dummy_csv_files):
    """
    5. Test: Verifies DatasetStatisticsCalculator computes mean, std, class counts, and memory.
    """
    _, train_path, _, _ = dummy_csv_files
    dataset = AegisDataset(train_path, target_column="label")

    stats = DatasetStatisticsCalculator.calculate_statistics(dataset)

    assert stats["num_samples"] == 100
    assert stats["num_features"] == 40
    assert len(stats["feature_means"]) == 40
    assert len(stats["feature_stds"]) == 40
    assert stats["memory_usage_mb"] > 0.0
    assert "dataset_hash" in stats


def test_balanced_sampler_creation(dummy_csv_files):
    """
    6. Test: Verifies BalancedSamplerFactory computes WeightedRandomSampler for imbalanced datasets.
    """
    _, train_path, _, _ = dummy_csv_files
    dataset = AegisDataset(train_path, target_column="label")

    sampler = BalancedSamplerFactory.create_balanced_sampler(dataset)

    assert isinstance(sampler, WeightedRandomSampler)
    assert sampler.num_samples == len(dataset)


def test_transform_pipeline_composition():
    """
    7. Test: Verifies NormalizeTransform and ComposeTransforms.
    """
    means = np.zeros(40, dtype=np.float32)
    stds = np.ones(40, dtype=np.float32) * 2.0

    to_tensor = ToTensorTransform()
    norm = NormalizeTransform(mean=means, std=stds)

    pipeline = ComposeTransforms([to_tensor, norm])

    raw_data = np.ones(40, dtype=np.float32) * 4.0
    transformed = pipeline(raw_data)

    assert isinstance(transformed, torch.Tensor)
    assert torch.allclose(transformed, torch.ones(40) * 2.0)


def test_nonexistent_dataset_path_raises_exception():
    """
    8. Test: Verifies non-existent CSV path raises FileNotFoundError.
    """
    with pytest.raises(FileNotFoundError, match="not found"):
        AegisDataset("non_existent_dataset.csv")


def test_missing_target_column_raises_exception(dummy_csv_files):
    """
    9. Test: Verifies missing target column raises ValueError.
    """
    _, train_path, _, _ = dummy_csv_files
    with pytest.raises(ValueError, match="Target column 'invalid_target' not found"):
        AegisDataset(train_path, target_column="invalid_target")


def test_empty_dataset_raises_exception(tmp_path):
    """
    10. Test: Verifies empty CSV dataset raises ValueError.
    """
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(columns=["feature_0", "label"]).to_csv(empty_csv, index=False)

    with pytest.raises(ValueError, match="empty"):
        AegisDataset(str(empty_csv), target_column="label")


def test_feature_and_label_schema_validation(tmp_path):
    """
    11. Test: Verifies data pipeline validates matching feature dimensions across splits.
    """
    df1 = pd.DataFrame(np.random.randn(20, 10), columns=[f"f_{i}" for i in range(10)])
    df1["label"] = 0

    df2 = pd.DataFrame(np.random.randn(20, 5), columns=[f"f_{i}" for i in range(5)])
    df2["label"] = 0

    ds1 = AegisDataset(df1, target_column="label")
    ds2 = AegisDataset(df2, target_column="label")

    config = TrainingConfig()
    pipeline = AegisDataPipeline(config)
    pipeline.train_dataset = ds1
    pipeline.val_dataset = ds2
    pipeline.test_dataset = ds1

    with pytest.raises(ValueError, match="Feature count mismatch"):
        pipeline._validate_schema_consistency()


def test_reproducible_batch_generation(dummy_csv_files):
    """
    12. Test: Verifies seeded DataLoaders yield identical mini-batch sequences across runs.
    """
    _, train_path, _, _ = dummy_csv_files
    dataset1 = AegisDataset(train_path, target_column="label")
    dataset2 = AegisDataset(train_path, target_column="label")

    loader1 = create_dataloader(dataset1, batch_size=16, shuffle=True, seed=123)
    loader2 = create_dataloader(dataset2, batch_size=16, shuffle=True, seed=123)

    b1_feats, b1_labels, _ = next(iter(loader1))
    b2_feats, b2_labels, _ = next(iter(loader2))

    assert torch.allclose(b1_feats, b2_feats)
    assert torch.equal(b1_labels, b2_labels)


def test_binary_classification_dataset_support(tmp_path):
    """
    13. Test: Verifies binary classification (0/1) dataset support.
    """
    binary_csv = tmp_path / "binary.csv"
    df = pd.DataFrame(np.random.randn(50, 40), columns=[f"f_{i}" for i in range(40)])
    df["label"] = np.random.randint(0, 2, size=50)
    df.to_csv(binary_csv, index=False)

    dataset = AegisDataset(str(binary_csv), target_column="label")
    assert dataset.num_classes == 2


def test_multiclass_classification_dataset_support(tmp_path):
    """
    14. Test: Verifies multi-class string label dataset support with automatic index encoding.
    """
    str_csv = tmp_path / "multiclass_str.csv"
    df = pd.DataFrame(np.random.randn(50, 40), columns=[f"f_{i}" for i in range(40)])
    df["label"] = np.random.choice(["DoS", "Probe", "R2L", "U2R", "Normal"], size=50)
    df.to_csv(str_csv, index=False)

    dataset = AegisDataset(str_csv, target_column="label")
    assert dataset.num_classes == 5
    assert len(dataset.class_mapping) == 5


def test_dataset_sha256_hash_generation(dummy_csv_files):
    """
    15. Test: Verifies AegisDataset generates a 64-character SHA256 hash.
    """
    _, train_path, _, _ = dummy_csv_files
    dataset = AegisDataset(train_path, target_column="label")

    hash_str = dataset.get_dataset_hash()
    assert len(hash_str) == 64
    assert isinstance(hash_str, str)


def test_pipeline_single_csv_splitting(tmp_path):
    """
    16. Test: Verifies AegisDataPipeline loads and splits a single CSV file dynamically.
    """
    single_csv = tmp_path / "all_data.csv"
    df = pd.DataFrame(np.random.randn(100, 40), columns=[f"f_{i}" for i in range(40)])
    df["label"] = np.random.randint(0, 5, size=100)
    df.to_csv(single_csv, index=False)

    config = TrainingConfig(
        dataset_path=str(single_csv),
        train_split=0.7,
        validation_split=0.15,
        test_split=0.15,
        batch_size=16,
    )
    pipeline = AegisDataPipeline(config, target_column="label")

    train_loader, val_loader, test_loader, meta = pipeline.setup_pipeline()

    assert len(train_loader.dataset) == 70
    assert len(val_loader.dataset) == 15
    assert len(test_loader.dataset) == 15


def test_full_data_pipeline_to_model_integration(dummy_csv_files):
    """
    17. Full Data Pipeline to Model Integration Test:

        Processed CSV
            ↓
        AegisDataset
            ↓
        Transforms
            ↓
        BalancedSampler (WeightedRandomSampler)
            ↓
        DataLoader (batch_size=16)
            ↓
        Batch Generator (16, 40) features & (16,) labels
            ↓
        AegisQuantumAI Model Forward Pass (Stage 1..8)
            ↓
        Output Logits (16, 5) & Softmax Probabilities (16, 5)

        Verifies seamless integration between data pipeline and hybrid quantum model!
    """
    dataset_dir, _, _, _ = dummy_csv_files

    # 1. Config
    config = TrainingConfig(
        dataset_path=dataset_dir,
        batch_size=16,
        train_split=0.7,
        validation_split=0.15,
        test_split=0.15,
    )

    # 2. Setup Data Pipeline with Balanced Sampler
    pipeline = AegisDataPipeline(config, target_column="label", use_balanced_sampler=True)
    train_loader, val_loader, test_loader, meta = pipeline.setup_pipeline()

    # 3. Instantiate AegisQuantumAI Model
    model = AegisQuantumAI(input_dim=40, num_classes=5)

    # 4. Fetch mini-batch from DataLoader
    feats_batch, labels_batch, sample_meta = next(iter(train_loader))

    assert feats_batch.shape == (16, 40)
    assert labels_batch.shape == (16,)

    # 5. Forward Pass through AegisQuantumAI model
    logits, probs, pred_meta = model(feats_batch, return_metadata=True)

    assert logits.shape == (16, 5)
    assert probs.shape == (16, 5)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(16), atol=1e-5)
    assert "predicted_class" in pred_meta
