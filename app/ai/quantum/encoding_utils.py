"""
Feature Normalization, Qubit Mapping & Encoding Utilities (Task 3.4).

Provides feature normalization into valid quantum parameter bounds [-π, π] and [0, 2π],
flexible classical feature to logical qubit mapping, and circuit depth estimation.
"""

import math
from typing import Tuple, Union
import torch
import torch.nn as nn
from app.core.logging import logger


class FeatureNormalizer(nn.Module):
    """
    Feature Normalizer for Quantum Encoding.

    Normalizes continuous latent feature vectors into physical quantum gate rotation
    ranges: [-π, π] or [0, 2π].

    Parameters
    ----------
    mode : str, default='pi'
        Normalization target range:
        - 'pi' or 'minus_pi_to_pi': Maps features to [-π, π] using tanh(x) * π.
        - 'two_pi' or 'zero_to_two_pi': Maps features to [0, 2π] using sigmoid(x) * 2π.

    Raises
    ------
    ValueError
        If normalization mode is invalid.
    """

    def __init__(self, mode: str = "pi") -> None:
        super().__init__()

        mode_clean = mode.strip().lower()
        if mode_clean in ("pi", "minus_pi_to_pi"):
            self.mode = "pi"
        elif mode_clean in ("two_pi", "zero_to_two_pi"):
            self.mode = "two_pi"
        else:
            raise ValueError(
                f"Invalid normalization_mode '{mode}'. Allowed options: 'pi', 'two_pi'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalizes input feature tensor.

        Parameters
        ----------
        x : torch.Tensor
            Feature tensor of shape (batch_size, seq_len, dim).

        Returns
        -------
        torch.Tensor
            Normalized tensor with values bounded in [-π, π] or [0, 2π].
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected input to be torch.Tensor, got {type(x).__name__}.")

        if self.mode == "pi":
            # tanh(x) maps to (-1, 1) -> multiply by π to map to (-π, π)
            return torch.tanh(x) * math.pi
        else:
            # sigmoid(x) maps to (0, 1) -> multiply by 2π to map to (0, 2π)
            return torch.sigmoid(x) * (2.0 * math.pi)


class QubitMapper(nn.Module):
    """
    Qubit Mapper.

    Maps input_dim classical features to num_qubits logical quantum channels.

    Strategies:
    - 'grouping' (default): Average-pools / linearly projects input_dim features down to num_qubits.
    - 'one_to_one': Maps 1 feature to 1 qubit. Automatically pads with zeros if input_dim < num_qubits,
      or truncates with a warning if input_dim > num_qubits.

    Parameters
    ----------
    input_dim : int
        Number of input features.
    num_qubits : int
        Target number of logical qubits.
    strategy : str, default='grouping'
        Mapping strategy: 'grouping' or 'one_to_one'.
    padding_strategy : str, default='zero'
        Padding strategy when input_dim < num_qubits: 'zero'.

    Raises
    ------
    ValueError
        If input_dim <= 0, num_qubits <= 0, or strategy is invalid.
    """

    def __init__(
        self,
        input_dim: int,
        num_qubits: int,
        strategy: str = "grouping",
        padding_strategy: str = "zero",
    ) -> None:
        super().__init__()

        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}.")

        if not isinstance(num_qubits, int) or num_qubits <= 0:
            raise ValueError(f"num_qubits must be a positive integer, got {num_qubits}.")

        self.input_dim = input_dim
        self.num_qubits = num_qubits
        self.strategy = strategy.strip().lower()
        self.padding_strategy = padding_strategy.strip().lower()

        if self.strategy not in ("grouping", "one_to_one"):
            raise ValueError(
                f"Invalid mapping strategy '{strategy}'. Allowed options: 'grouping', 'one_to_one'."
            )

        if self.strategy == "grouping" and input_dim != num_qubits:
            # Linear projection layer for grouping feature channels to num_qubits
            self.projection = nn.Linear(input_dim, num_qubits)
        else:
            self.projection = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Maps feature tensor to num_qubits dimension.

        Parameters
        ----------
        x : torch.Tensor
            Normalized feature tensor of shape (batch_size, seq_len, input_dim).

        Returns
        -------
        torch.Tensor
            Mapped feature tensor of shape (batch_size, seq_len, num_qubits).
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected input to be torch.Tensor, got {type(x).__name__}.")

        batch_size, seq_len, feat_dim = x.shape

        if feat_dim != self.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected input_dim={self.input_dim}, got {feat_dim}."
            )

        if self.strategy == "grouping":
            if self.projection is not None:
                return self.projection(x)
            return x

        elif self.strategy == "one_to_one":
            if feat_dim == self.num_qubits:
                return x

            elif feat_dim < self.num_qubits:
                # Pad with zeros along feature dimension
                pad_size = self.num_qubits - feat_dim
                pad_tensor = torch.zeros(
                    batch_size, seq_len, pad_size, device=x.device, dtype=x.dtype
                )
                return torch.cat([x, pad_tensor], dim=-1)

            else:  # feat_dim > self.num_qubits
                logger.warning(
                    f"[QubitMapper] Input dimension ({feat_dim}) exceeds target qubits ({self.num_qubits}). "
                    f"Truncating features to first {self.num_qubits} channels."
                )
                return x[:, :, : self.num_qubits]

        return x


def estimate_circuit_depth(num_qubits: int, encoding_method: str = "angle") -> int:
    """
    Estimates quantum circuit depth for quantum encoding layer.

    Parameters
    ----------
    num_qubits : int
        Number of logical qubits.
    encoding_method : str, default='angle'
        Encoding method identifier.

    Returns
    -------
    int
        Estimated circuit depth.
    """
    method = encoding_method.strip().lower()
    if method == "angle":
        # Angle encoding uses 3 single-qubit rotation gates (Rx, Ry, Rz) per qubit in parallel = depth 3
        return 3
    elif method == "amplitude":
        # State preparation requires 2^N CNOT gates
        return 2 ** min(num_qubits, 10)
    elif method == "basis":
        return num_qubits
    return 3
