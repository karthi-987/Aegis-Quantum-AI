"""
Encoding Strategies for Quantum Feature Encoder (Task 3.4).

Provides configurable quantum feature encoding strategies for mapping classical
feature values to quantum rotation parameters and state vector interfaces.

RESEARCH BACKGROUND:
--------------------
1. Angle Encoding (Implemented as default):
   Maps N feature values to N qubit rotation angles θ_i = f(x_i) using single-qubit
   rotation gates (Rx, Ry, Rz).
   - Advantage: Requires constant depth O(1) single-qubit rotations per qubit, scales linearly,
     avoids deep state-preparation circuits that cause decoherence on NISQ hardware,
     and produces smooth differentiable parameter spaces suitable for VQC optimization.

2. Amplitude Encoding (Interface prepared):
   Encodes 2^N features into the complex amplitudes of an N-qubit state vector |ψ⟩ = ∑ x_i |i⟩.
   - Advantage: Exponential memory density.
   - Disadvantage: Requires O(2^N) CNOT gates to prepare arbitrary state vectors on NISQ hardware.

3. Basis Encoding (Interface prepared):
   Encodes discrete/boolean feature vectors into computational basis states |x_1 x_2 ... x_N⟩.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import torch
import torch.nn as nn


class BaseEncodingStrategy(nn.Module, ABC):
    """
    Abstract Base Class for Quantum Feature Encoding Strategies.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    @abstractmethod
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Encodes normalized features into quantum parameter tensors.

        Parameters
        ----------
        x : torch.Tensor
            Normalized feature tensor of shape (batch_size, seq_len, num_qubits).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary of quantum parameters (e.g. {'rx': rx_tensor, 'ry': ry_tensor, 'rz': rz_tensor}).
        """
        pass


class AngleEncodingStrategy(BaseEncodingStrategy):
    """
    Angle Encoding Strategy.

    Transforms normalized feature values into single-qubit rotation parameters:
    - Rx angles: Direct normalized features θ_x = x
    - Ry angles: Scaled rotation θ_y = x * (π / 2)
    - Rz angles: Phase rotation θ_z = x * π

    Preserves feature ordering and tensor rank.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Generates Rx, Ry, and Rz rotation parameter tensors.

        Parameters
        ----------
        x : torch.Tensor
            Normalized feature tensor of shape (batch_size, seq_len, num_qubits).

        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing 'rx', 'ry', and 'rz' parameter tensors.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"Expected input to be torch.Tensor, got {type(x).__name__}."
            )

        rx = x
        ry = x * 0.5
        rz = x * 0.25

        return {
            "rx": rx,
            "ry": ry,
            "rz": rz,
        }


class AmplitudeEncodingStrategy(BaseEncodingStrategy):
    """
    Amplitude Encoding Strategy Interface (Stub for future extension).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        raise NotImplementedError(
            "AmplitudeEncodingStrategy is an interface stub reserved for future quantum hardware integrations. "
            "Use 'angle' encoding for NISQ hardware."
        )


class BasisEncodingStrategy(BaseEncodingStrategy):
    """
    Basis Encoding Strategy Interface (Stub for future extension).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        raise NotImplementedError(
            "BasisEncodingStrategy is an interface stub reserved for discrete binary quantum encoding. "
            "Use 'angle' encoding for continuous feature embeddings."
        )


def get_encoding_strategy(method: str) -> BaseEncodingStrategy:
    """
    Factory function to retrieve encoding strategy instance by name.

    Parameters
    ----------
    method : str
        Encoding method identifier: 'angle', 'amplitude', or 'basis'.

    Returns
    -------
    BaseEncodingStrategy

    Raises
    ------
    ValueError
        If method is unsupported.
    """
    method_clean = method.strip().lower()
    if method_clean == "angle":
        return AngleEncodingStrategy()
    elif method_clean == "amplitude":
        return AmplitudeEncodingStrategy()
    elif method_clean == "basis":
        return BasisEncodingStrategy()
    else:
        raise ValueError(
            f"Unsupported encoding_method '{method}'. Allowed options: 'angle', 'amplitude', 'basis'."
        )
