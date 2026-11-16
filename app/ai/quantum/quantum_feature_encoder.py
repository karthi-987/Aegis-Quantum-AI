"""
Quantum Feature Encoder (QFE) Module for Aegis Quantum AI (Task 3.4).

Converts compressed classical feature vectors into quantum-ready rotation parameters
and metadata for downstream PennyLane Variational Quantum Circuits (VQC).
"""

from datetime import datetime, timezone
from typing import Any, Dict, Tuple, Union
import torch
import torch.nn as nn

from app.ai.quantum.encoding_strategies import (
    BaseEncodingStrategy,
    get_encoding_strategy,
)
from app.ai.quantum.encoding_utils import (
    FeatureNormalizer,
    QubitMapper,
    estimate_circuit_depth,
)
from app.core.logging import logger


class QuantumFeatureEncoder(nn.Module):
    """
    Quantum Feature Encoder (QFE) Module.

    Transforms classical latent vectors into normalized quantum rotation parameters
    (Rx, Ry, Rz angles) and generates execution metadata for PennyLane quantum circuits.

    Pipeline:
        Input Features (B, S, input_dim)
            ↓
        Qubit Mapper (input_dim → num_qubits)
            ↓
        Feature Normalizer (Range [-π, π] or [0, 2π])
            ↓
        Angle Encoder (Rx, Ry, Rz Parameter Tensors)
            ↓
        Quantum Parameters Dict + Metadata Dict

    Parameters
    ----------
    input_dim : int
        Dimension of incoming compressed feature vector (must be positive integer).
    num_qubits : int, default=8
        Target number of logical qubits (must be positive integer).
    encoding_method : str, default='angle'
        Encoding strategy: 'angle', 'amplitude', or 'basis'.
    normalization_mode : str, default='pi'
        Target parameter range: 'pi' ([-π, π]) or 'two_pi' ([0, 2π]).
    mapping_strategy : str, default='grouping'
        Feature-to-qubit mapping strategy: 'grouping' or 'one_to_one'.
    padding_strategy : str, default='zero'
        Padding strategy when features < qubits: 'zero'.

    Raises
    ------
    ValueError
        If input_dim <= 0, num_qubits <= 0, or unsupported encoding method/mode.
    """

    def __init__(
        self,
        input_dim: int,
        num_qubits: int = 8,
        encoding_method: str = "angle",
        normalization_mode: str = "pi",
        mapping_strategy: str = "grouping",
        padding_strategy: str = "zero",
    ) -> None:
        super().__init__()

        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}.")

        if not isinstance(num_qubits, int) or num_qubits <= 0:
            raise ValueError(f"num_qubits must be a positive integer, got {num_qubits}.")

        self.input_dim = input_dim
        self.num_qubits = num_qubits
        self.encoding_method = encoding_method.strip().lower()
        self.normalization_mode = normalization_mode.strip().lower()
        self.mapping_strategy = mapping_strategy.strip().lower()
        self.padding_strategy = padding_strategy.strip().lower()

        # Strategy & Sub-modules
        self.encoder_strategy: BaseEncodingStrategy = get_encoding_strategy(
            self.encoding_method
        )
        self.mapper = QubitMapper(
            input_dim=input_dim,
            num_qubits=num_qubits,
            strategy=self.mapping_strategy,
            padding_strategy=self.padding_strategy,
        )
        self.normalizer = FeatureNormalizer(mode=self.normalization_mode)

        self.circuit_depth = estimate_circuit_depth(num_qubits, self.encoding_method)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """
        Forward pass for Quantum Feature Encoder.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (batch_size, seq_len, input_dim) or (batch_size, input_dim).
            If 2D, automatically unsqueezed to 3D.

        Returns
        -------
        Tuple[Dict[str, torch.Tensor], Dict[str, Any]]
            - Dictionary of encoded quantum parameter tensors ('rx', 'ry', 'rz').
            - Metadata dictionary describing quantum circuit configurations.

        Raises
        ------
        TypeError
            If x is not a PyTorch Tensor.
        ValueError
            If x is not 2D or 3D, or feature dimension does not match input_dim.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"Expected input x to be a torch.Tensor, got {type(x).__name__}."
            )

        # Handle 2D tensor (batch_size, input_dim) by unsqueezing to (batch_size, 1, input_dim)
        if x.dim() == 2:
            x = x.unsqueeze(1)

        if x.dim() != 3:
            raise ValueError(
                f"Expected 2D (batch_size, input_dim) or 3D (batch_size, seq_len, input_dim) input tensor, "
                f"got shape {tuple(x.shape)} ({x.dim()}D)."
            )

        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected input_dim={self.input_dim}, "
                f"got {x.shape[-1]} (input shape: {tuple(x.shape)})."
            )

        # Step 1: Map features to num_qubits dimension -> (B, S, num_qubits)
        mapped_x = self.mapper(x)

        # Step 2: Normalize mapped qubit features to valid quantum range [-π, π] or [0, 2π]
        normalized_x = self.normalizer(mapped_x)

        # Step 3: Encode into quantum rotation parameters (Rx, Ry, Rz)
        encoded_parameters = self.encoder_strategy(normalized_x)

        # Step 4: Construct encoding metadata dictionary
        metadata: Dict[str, Any] = {
            "encoding_method": self.encoding_method,
            "normalization_mode": self.normalizer.mode,
            "number_of_features": self.input_dim,
            "number_of_qubits": self.num_qubits,
            "compression_ratio": round(self.input_dim / self.num_qubits, 4),
            "estimated_circuit_depth": self.circuit_depth,
            "encoding_timestamp": datetime.now(timezone.utc).isoformat(),
        }

        return encoded_parameters, metadata

    def __repr__(self) -> str:
        return (
            f"QuantumFeatureEncoder("
            f"input_dim={self.input_dim}, "
            f"num_qubits={self.num_qubits}, "
            f"encoding_method='{self.encoding_method}', "
            f"normalization_mode='{self.normalization_mode}'"
            f")"
        )
