"""
DataLoader Factory Module for Aegis Quantum AI (Task 4.2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Importance of Reproducible Batch Generation:
Seeding the PyTorch torch.Generator inside the DataLoader ensures that batch shuffling and weighted sampling
produce identical mini-batch sequences across independent training runs, guaranteeing reproducible gradient descent steps.
"""

from typing import Dict, Any, Optional, Tuple
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from app.training.config.training_config import TrainingConfig
from app.core.logging import logger


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    sampler: Optional[Sampler] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    seed: Optional[int] = 42,
) -> DataLoader:
    """
    Instantiates PyTorch DataLoader with reproducible generator seed and optimized threading parameters.

    Parameters
    ----------
    dataset : Dataset
        PyTorch Dataset instance.
    batch_size : int, default=32
        Mini-batch size.
    shuffle : bool, default=True
        Whether to shuffle data (must be False if sampler is provided).
    sampler : Optional[Sampler], default=None
        Custom PyTorch Sampler instance.
    num_workers : int, default=0
        Number of background DataLoader worker processes.
    pin_memory : bool, default=False
        Whether to pin memory for fast CUDA host-to-device transfer.
    drop_last : bool, default=False
        Whether to drop incomplete final batch.
    seed : Optional[int], default=42
        Generator seed for batch shuffling reproducibility.

    Returns
    -------
    DataLoader
        Configured PyTorch DataLoader.
    """
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    # PyTorch requires shuffle=False if sampler is provided
    actual_shuffle = shuffle if sampler is None else False

    kwargs: Dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": actual_shuffle,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
        "generator": generator,
    }

    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2

    loader = DataLoader(**kwargs)
    return loader


def create_training_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    config: TrainingConfig,
    train_sampler: Optional[Sampler] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates train, validation, and test DataLoader instances from TrainingConfig.

    Parameters
    ----------
    train_dataset : Dataset
    val_dataset : Dataset
    test_dataset : Dataset
    config : TrainingConfig
    train_sampler : Optional[Sampler], default=None

    Returns
    -------
    Tuple[DataLoader, DataLoader, DataLoader]
        (train_loader, val_loader, test_loader)
    """
    train_loader = create_dataloader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        shuffle=config.shuffle,
        sampler=train_sampler,
        num_workers=config.num_workers,
        pin_memory=config.use_cuda and torch.cuda.is_available(),
        drop_last=False,
        seed=config.seed,
    )

    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        sampler=None,
        num_workers=config.num_workers,
        pin_memory=config.use_cuda and torch.cuda.is_available(),
        drop_last=False,
        seed=config.seed,
    )

    test_loader = create_dataloader(
        dataset=test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        sampler=None,
        num_workers=config.num_workers,
        pin_memory=config.use_cuda and torch.cuda.is_available(),
        drop_last=False,
        seed=config.seed,
    )

    logger.info(
        f"[DataLoaderFactory] Created DataLoaders | batch_size={config.batch_size} "
        f"| train_batches={len(train_loader)} | val_batches={len(val_loader)} | test_batches={len(test_loader)}"
    )

    return train_loader, val_loader, test_loader
