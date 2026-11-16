"""
Input Preprocessing Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Robust Production Feature Preprocessing:
Validates input shape, handles missing/NaN values, converts lists/NumPy/DataFrames to
float32 PyTorch Tensors, applies feature scaling normalization, and handles device transfer.
"""

from typing import Any, Dict, List, Optional, Union, Tuple
import numpy as np
import torch

from app.core.logging import logger
from app.inference.nsl_kdd_preprocessor import preprocess_nsl_kdd_for_inference


class InputPreprocessor:
    """
    Production Input Preprocessor for Aegis Quantum AI models.

    Converts raw feature vectors, arrays, or DataFrames into formatted float32
    PyTorch tensors ready for model forward pass.

    Parameters
    ----------
    input_dim : int, default=40
        Expected number of input features.
    mean : Optional[Union[List[float], np.ndarray]], default=None
        Feature means for standardization scaling.
    std : Optional[Union[List[float], np.ndarray]], default=None
        Feature standard deviations for standardization scaling.
    fill_missing_value : float, default=0.0
        Fallback value for NaNs or Infinite values.
    """

    def __init__(
        self,
        input_dim: int = 40,
        mean: Optional[Union[List[float], np.ndarray]] = None,
        std: Optional[Union[List[float], np.ndarray]] = None,
        fill_missing_value: float = 0.0,
    ) -> None:
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}.")

        self.input_dim = input_dim
        self.fill_missing_value = fill_missing_value

        self.mean: Optional[np.ndarray] = np.array(mean, dtype=np.float32) if mean is not None else None
        self.std: Optional[np.ndarray] = np.array(std, dtype=np.float32) if std is not None else None

        if self.mean is not None and self.mean.shape[0] != input_dim:
            raise ValueError(f"Mean shape {self.mean.shape} does not match input_dim {input_dim}.")

        if self.std is not None:
            if self.std.shape[0] != input_dim:
                raise ValueError(f"Std shape {self.std.shape} does not match input_dim {input_dim}.")
            self.std = np.where(self.std == 0.0, 1.0, self.std)  # Prevent division by zero

    def to_numpy(self, x: Any) -> np.ndarray:
        """
        Converts arbitrary input types (list, pd.DataFrame, pd.Series, torch.Tensor) to NumPy float32 array.
        """
        if isinstance(x, torch.Tensor):
            arr = x.detach().cpu().numpy()
        elif hasattr(x, "values"):  # pandas DataFrame or Series
            arr = x.values
        elif isinstance(x, (list, tuple)):
            arr = np.array(x, dtype=np.float32)
        elif isinstance(x, np.ndarray):
            arr = x.copy()
        else:
            raise TypeError(f"Unsupported input type '{type(x)}'. Expected list, np.ndarray, pd.DataFrame, or torch.Tensor.")

        return np.asarray(arr, dtype=np.float32)

    def preprocess(
        self,
        x: Any,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """
        Executes complete preprocessing pipeline: shape normalization, missing value handling,
        optional standardization, and PyTorch tensor conversion.

        Parameters
        ----------
        x : Any
            Input features (1D vector or 2D batch).
        device : torch.device, default=cpu
            Target PyTorch device.

        Returns
        -------
        torch.Tensor
            2D float32 tensor of shape (batch_size, input_dim) on target device.
        """
        arr = self.to_numpy(x)

        # Reshape 1D vector to 2D batch
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(f"Input array must be 1D or 2D, got shape {arr.shape}.")

        # Feature dimension check
        if arr.shape[1] != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} features, but got {arr.shape[1]}. Shape: {arr.shape}")

        # Missing value imputation (NaN & Inf check)
        if np.isnan(arr).any() or np.isinf(arr).any():
            logger.warning("[InputPreprocessor] Input contains NaN or Inf. Replacing with fill_missing_value.")
            arr = np.nan_to_num(arr, nan=self.fill_missing_value, posinf=self.fill_missing_value, neginf=self.fill_missing_value)

        # Standardization if parameters are fitted
        if self.mean is not None and self.std is not None:
            arr = (arr - self.mean) / self.std

        tensor = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
        return tensor
