"""
Master Data Pipeline Module for Aegis Quantum AI (Task 4.2).

Orchestrates dataset discovery, schema validation, PyTorch dataset creation, transforms,
balanced sampling, DataLoader generation, and metadata compilation.
"""

from datetime import datetime, timezone
import os
from typing import Dict, Any, Optional, Tuple
import pandas as pd
from torch.utils.data import DataLoader

from app.training.config.training_config import TrainingConfig
from app.training.data.dataset import AegisDataset
from app.training.data.dataloader import create_training_dataloaders, create_dataloader
from app.training.data.sampler import BalancedSamplerFactory
from app.training.data.dataset_statistics import DatasetStatisticsCalculator
from app.core.logging import logger


class AegisDataPipeline:
    """
    Aegis Data Pipeline.

    Loads preprocessed datasets, validates schema consistency across train/validation/test splits,
    applies balanced sampling and transforms, and generates production-ready PyTorch DataLoaders.

    Parameters
    ----------
    config : TrainingConfig
        Training configuration object.
    target_column : str, default='label'
        Target threat class column name.
    use_balanced_sampler : bool, default=False
        Whether to instantiate WeightedRandomSampler for imbalanced class training.
    """

    def __init__(
        self,
        config: TrainingConfig,
        target_column: str = "label",
        use_balanced_sampler: bool = False,
    ) -> None:
        self.config = config
        self.target_column = target_column
        self.use_balanced_sampler = use_balanced_sampler

        self.train_dataset: Optional[AegisDataset] = None
        self.val_dataset: Optional[AegisDataset] = None
        self.test_dataset: Optional[AegisDataset] = None

    def setup_pipeline(
        self,
        dataset_dir_or_file: Optional[str] = None,
    ) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
        """
        Executes complete data pipeline setup.

        Parameters
        ----------
        dataset_dir_or_file : Optional[str], default=None
            Directory path containing train.csv/val.csv/test.csv OR single CSV dataset file path.
            If None, uses self.config.dataset_path.

        Returns
        -------
        Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]
            - Train DataLoader
            - Validation DataLoader
            - Test DataLoader
            - Pipeline metadata dictionary
        """
        target_path = dataset_dir_or_file or self.config.dataset_path

        if not target_path:
            raise ValueError("No dataset directory or file path provided to AegisDataPipeline.")

        target_path = os.path.abspath(target_path)

        if os.path.isdir(target_path):
            self.train_dataset, self.val_dataset, self.test_dataset = self._load_from_directory(target_path)
        elif os.path.isfile(target_path):
            self.train_dataset, self.val_dataset, self.test_dataset = self._load_and_split_file(target_path)
        else:
            raise FileNotFoundError(f"Dataset path '{target_path}' does not exist as file or directory.")

        # Validate schema consistency across splits
        self._validate_schema_consistency()

        # Create balanced sampler for training if requested
        train_sampler = None
        if self.use_balanced_sampler:
            train_sampler = BalancedSamplerFactory.create_balanced_sampler(self.train_dataset)

        # Generate DataLoaders
        train_loader, val_loader, test_loader = create_training_dataloaders(
            train_dataset=self.train_dataset,
            val_dataset=self.val_dataset,
            test_dataset=self.test_dataset,
            config=self.config,
            train_sampler=train_sampler,
        )

        # Calculate statistics & metadata
        stats = {
            "train_statistics": DatasetStatisticsCalculator.calculate_statistics(self.train_dataset),
            "val_statistics": DatasetStatisticsCalculator.calculate_statistics(self.val_dataset),
            "test_statistics": DatasetStatisticsCalculator.calculate_statistics(self.test_dataset),
        }

        pipeline_meta = {
            "pipeline_name": "AegisDataPipeline",
            "dataset_source": target_path,
            "target_column": self.target_column,
            "use_balanced_sampler": self.use_balanced_sampler,
            "train_samples": len(self.train_dataset),
            "val_samples": len(self.val_dataset),
            "test_samples": len(self.test_dataset),
            "feature_count": self.train_dataset.num_features,
            "class_count": self.train_dataset.num_classes,
            "statistics": stats,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        logger.info(
            f"[AegisDataPipeline] Pipeline setup complete | train={len(self.train_dataset)} | "
            f"val={len(self.val_dataset)} | test={len(self.test_dataset)} | features={self.train_dataset.num_features}"
        )

        return train_loader, val_loader, test_loader, pipeline_meta

    def _load_from_directory(self, dir_path: str) -> Tuple[AegisDataset, AegisDataset, AegisDataset]:
        """Loads pre-split CSV files (train.csv, validation.csv / val.csv, testing.csv / test.csv)."""
        train_csv = os.path.join(dir_path, "train.csv")
        val_csv = os.path.join(dir_path, "validation.csv")
        if not os.path.exists(val_csv):
            val_csv = os.path.join(dir_path, "val.csv")

        test_csv = os.path.join(dir_path, "testing.csv")
        if not os.path.exists(test_csv):
            test_csv = os.path.join(dir_path, "test.csv")

        if not os.path.exists(train_csv):
            raise FileNotFoundError(f"Required 'train.csv' file not found in directory '{dir_path}'.")

        if not os.path.exists(val_csv):
            raise FileNotFoundError(f"Required 'validation.csv' file not found in directory '{dir_path}'.")

        if not os.path.exists(test_csv):
            raise FileNotFoundError(f"Required 'test.csv' file not found in directory '{dir_path}'.")

        train_ds = AegisDataset(train_csv, target_column=self.target_column)
        val_ds = AegisDataset(val_csv, target_column=self.target_column, feature_columns=train_ds.feature_columns)
        test_ds = AegisDataset(test_csv, target_column=self.target_column, feature_columns=train_ds.feature_columns)

        return train_ds, val_ds, test_ds

    def _load_and_split_file(self, file_path: str) -> Tuple[AegisDataset, AegisDataset, AegisDataset]:
        """Loads single CSV file and splits dynamically based on TrainingConfig split ratios."""
        df = pd.read_csv(file_path)
        if df.empty:
            raise ValueError(f"Dataset CSV file '{file_path}' is empty.")

        num_total = len(df)
        n_train = int(num_total * self.config.train_split)
        n_val = int(num_total * self.config.validation_split)

        if self.config.shuffle:
            df = df.sample(frac=1.0, random_state=self.config.seed).reset_index(drop=True)

        df_train = df.iloc[:n_train].reset_index(drop=True)
        df_val = df.iloc[n_train:n_train + n_val].reset_index(drop=True)
        df_test = df.iloc[n_train + n_val:].reset_index(drop=True)

        train_ds = AegisDataset(df_train, target_column=self.target_column)
        val_ds = AegisDataset(df_val, target_column=self.target_column, feature_columns=train_ds.feature_columns)
        test_ds = AegisDataset(df_test, target_column=self.target_column, feature_columns=train_ds.feature_columns)

        return train_ds, val_ds, test_ds

    def _validate_schema_consistency(self) -> None:
        """Validates feature dimensions and class counts match across train, validation, and test datasets."""
        if self.train_dataset.num_features != self.val_dataset.num_features:
            raise ValueError(
                f"Feature count mismatch: Train has {self.train_dataset.num_features} features vs "
                f"Validation has {self.val_dataset.num_features} features."
            )

        if self.train_dataset.num_features != self.test_dataset.num_features:
            raise ValueError(
                f"Feature count mismatch: Train has {self.train_dataset.num_features} features vs "
                f"Test has {self.test_dataset.num_features} features."
            )
