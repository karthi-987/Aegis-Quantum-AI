"""
Training Utilities Module for Aegis Quantum AI (Task 4.3).

Provides device transfers, model mode setters, GPU cache clearing, and training time estimation helpers.
"""

from typing import Dict, Any, Union
import torch
import torch.nn as nn
from app.training.config.seed_manager import SeedManager


def set_training_mode(model: nn.Module) -> None:
    """Sets PyTorch model to training mode (.train())."""
    model.train()


def set_eval_mode(model: nn.Module) -> None:
    """Sets PyTorch model to evaluation mode (.eval())."""
    model.eval()


def move_to_device(
    data: Union[torch.Tensor, Dict[str, Any], list, tuple],
    device: torch.device,
) -> Union[torch.Tensor, Dict[str, Any], list, tuple]:
    """
    Recursively moves PyTorch tensors to target device.

    Parameters
    ----------
    data : Union[torch.Tensor, Dict[str, Any], list, tuple]
        Target tensor or nested container of tensors.
    device : torch.device
        Destination PyTorch device.

    Returns
    -------
    Union[torch.Tensor, Dict[str, Any], list, tuple]
        Tensor or container with tensors moved to device.
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [move_to_device(v, device) for v in data]
    elif isinstance(data, tuple):
        return tuple(move_to_device(v, device) for v in data)
    return data


def count_trainable_parameters(model: nn.Module) -> int:
    """Returns trainable parameter count of model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def clear_gpu_cache() -> None:
    """Clears PyTorch CUDA GPU memory cache if CUDA is available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seed_everything(seed: int = 42, deterministic: bool = True) -> Dict[str, Any]:
    """Global seed alias calling SeedManager."""
    return SeedManager.set_seed(seed=seed, deterministic=deterministic)


def estimate_training_time(
    elapsed_sec: float,
    completed_epochs: int,
    total_epochs: int,
) -> Dict[str, Any]:
    """
    Estimates remaining training duration and ETA.

    Parameters
    ----------
    elapsed_sec : float
        Elapsed training duration in seconds.
    completed_epochs : int
        Number of finished epochs.
    total_epochs : int
        Total target training epochs.

    Returns
    -------
    Dict[str, Any]
        Time estimation dictionary containing:
        - sec_per_epoch: float
        - remaining_sec: float
        - remaining_min: float
    """
    if completed_epochs <= 0:
        return {"sec_per_epoch": 0.0, "remaining_sec": 0.0, "remaining_min": 0.0}

    sec_per_epoch = elapsed_sec / completed_epochs
    remaining_epochs = total_epochs - completed_epochs
    remaining_sec = max(0.0, sec_per_epoch * remaining_epochs)

    return {
        "sec_per_epoch": round(sec_per_epoch, 2),
        "remaining_sec": round(remaining_sec, 2),
        "remaining_min": round(remaining_sec / 60.0, 2),
    }
