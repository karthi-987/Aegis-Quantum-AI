"""
Data Transform System for Aegis Quantum AI (Task 4.2).

Provides PyTorch tensor conversions, z-score feature normalization, and transform composition.
"""

from typing import List, Callable, Union, Optional
import numpy as np
import torch


class ToTensorTransform:
    """Converts NumPy arrays or Python lists to PyTorch Tensors."""

    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        self.dtype = dtype

    def __call__(self, x: Union[np.ndarray, torch.Tensor, list]) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(dtype=self.dtype)
        return torch.tensor(x, dtype=self.dtype)


class NormalizeTransform:
    """
    Applies z-score feature normalization: z = (x - mean) / std.

    Parameters
    ----------
    mean : Union[np.ndarray, torch.Tensor, float]
        Feature mean array or scalar.
    std : Union[np.ndarray, torch.Tensor, float]
        Feature std array or scalar.
    eps : float, default=1e-8
        Epsilon for numerical division stability.
    """

    def __init__(
        self,
        mean: Union[np.ndarray, torch.Tensor, float],
        std: Union[np.ndarray, torch.Tensor, float],
        eps: float = 1e-8,
    ) -> None:
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.eps = eps

        # Avoid zero division
        self.std = np.where(self.std < eps, eps, self.std)

    def __call__(self, x: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        if isinstance(x, torch.Tensor):
            mean_t = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
            std_t = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)
            return (x - mean_t) / std_t
        return (x - self.mean) / self.std


class ComposeTransforms:
    """
    Chains multiple transformations sequentially.

    Parameters
    ----------
    transforms : List[Callable]
        List of transform callables.
    """

    def __init__(self, transforms: List[Callable]) -> None:
        self.transforms = transforms

    def __call__(self, x: Any) -> Any:
        for t in self.transforms:
            x = t(x)
        return x
