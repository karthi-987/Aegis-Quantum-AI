"""
Data Package for Aegis Quantum AI (Task 4.2).

Provides AegisDataset, DataLoader creation factory, AegisDataPipeline, transforms, and samplers.
"""

from app.training.data.dataset import AegisDataset
from app.training.data.dataloader import create_dataloader, create_training_dataloaders
from app.training.data.transforms import ToTensorTransform, NormalizeTransform, ComposeTransforms
from app.training.data.sampler import BalancedSamplerFactory
from app.training.data.dataset_statistics import DatasetStatisticsCalculator
from app.training.data.data_pipeline import AegisDataPipeline

__all__ = [
    "AegisDataset",
    "create_dataloader",
    "create_training_dataloaders",
    "ToTensorTransform",
    "NormalizeTransform",
    "ComposeTransforms",
    "BalancedSamplerFactory",
    "DatasetStatisticsCalculator",
    "AegisDataPipeline",
]
