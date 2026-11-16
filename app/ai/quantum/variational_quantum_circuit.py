"""
Variational Quantum Circuit (VQC) Module for Aegis Quantum AI (Task 3.5).

Implements a differentiable PennyLane-based Variational Quantum Circuit that receives
encoded quantum parameters and produces quantum feature representations for Hybrid Fusion.

RESEARCH & ARCHITECTURAL MOTIVATION:
------------------------------------
1. Why Variational Quantum Circuits are used:
   NISQ quantum hardware lacks fault-tolerant error correction. VQCs function as
   hybrid quantum-classical neural networks where parameterized quantum gates U(θ)
   manipulate quantum states in Hilbert space, and classical backpropagation optimizes
   variational parameters θ.

2. Why Strongly Entangling Layers are selected:
   Strongly Entangling Layers apply arbitrary single-qubit rotations (Rx, Ry, Rz) followed
   by multi-qubit entangling gates (CNOTs across Ring, Linear, or Full topologies).
   This creates high expressibility and entangling capability, enabling the circuit
   to model complex feature correlations that classical neural networks struggle to represent.

3. How Trainable Quantum Parameters Improve Representation Learning:
   The variational weights θ of the Rx, Ry, Rz gates are PyTorch nn.Parameters. During end-to-end
   training, PyTorch autograd backpropagates gradients through the PennyLane QNode via parameter-shift
   rules or adjoint differentiation, optimizing the quantum unitary transformation to maximize
   class separation in Hilbert space.

4. Future Compatibility with Real Quantum Hardware:
   The QuantumDeviceManager abstracts device creation. Switching from local simulation
   ('default.qubit', 'lightning.qubit') to real quantum hardware ('ibm_quantum', 'aws_braket')
   requires changing only the configuration without altering any circuit or PyTorch code.
"""

import time
from typing import Any, Dict, Optional, Tuple, Union
import torch
import torch.nn as nn

from app.ai.quantum.quantum_layers import QuantumLayer
from app.ai.quantum.encoding_utils import estimate_circuit_depth
from app.core.logging import logger


class VariationalQuantumCircuit(nn.Module):
    """
    Variational Quantum Circuit (VQC) Master Module.

    Pipeline:
        Input Quantum Parameters (Dict {'rx', 'ry', 'rz'} or Tensor)
            ↓
        Angle Embedding (Single-qubit Rx, Ry, Rz rotations)
            ↓
        Variational Layers (Strongly Entangling parameterized rotations)
            ↓
        Entanglement Block (Ring / Linear / Full CNOT topology)
            ↓
        Measurement Layer (PauliZ Expectation Values)
            ↓
        Quantum Feature Tensor (B, num_qubits) + Execution Metadata

    Parameters
    ----------
    num_qubits : int, default=8
        Number of logical qubits.
    num_layers : int, default=2
        Number of variational quantum layers.
    device_name : str, default='default.qubit'
        Target PennyLane device ('default.qubit', 'lightning.qubit', 'ibm_quantum', 'aws_braket').
    shots : Optional[int], default=None
        Number of measurement shots (None for exact analytic expectation values).
    entanglement_strategy : str, default='ring'
        CNOT entanglement topology: 'ring', 'linear', or 'full'.
    measurement_type : str, default='pauliz'
        Measurement operator: 'pauliz', 'paulix', or 'pauliy'.
    seed : Optional[int], default=None
        Random seed for device reproducibility.

    Raises
    ------
    ValueError
        If num_qubits <= 0, num_layers <= 0, or parameters are invalid.
    """

    def __init__(
        self,
        num_qubits: int = 8,
        num_layers: int = 2,
        device_name: str = "default.qubit",
        shots: Optional[int] = None,
        entanglement_strategy: str = "ring",
        measurement_type: str = "pauliz",
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()

        if not isinstance(num_qubits, int) or num_qubits <= 0:
            raise ValueError(f"num_qubits must be a positive integer, got {num_qubits}.")

        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError(f"num_layers must be a positive integer, got {num_layers}.")

        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.device_name = device_name.strip().lower()
        self.shots = shots
        self.entanglement_strategy = entanglement_strategy.strip().lower()
        self.measurement_type = measurement_type.strip().lower()
        self.seed = seed

        # PyTorch Quantum Layer Wrapper
        self.quantum_layer = QuantumLayer(
            num_qubits=num_qubits,
            num_layers=num_layers,
            device_name=self.device_name,
            shots=shots,
            entanglement_strategy=self.entanglement_strategy,
            measurement_type=self.measurement_type,
            seed=seed,
        )

        # Estimate circuit depth: 3 (angle embedding) + num_layers * (3 + entanglement_depth)
        ent_depth = 2 if self.entanglement_strategy == "ring" else (1 if self.entanglement_strategy == "linear" else num_qubits)
        self.circuit_depth = 3 + num_layers * (3 + ent_depth)

    @property
    def weights(self) -> nn.Parameter:
        """Access trainable variational quantum parameters."""
        return self.quantum_layer.weights

    def forward(
        self,
        params: Union[Dict[str, torch.Tensor], torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Forward pass for Variational Quantum Circuit.

        Parameters
        ----------
        params : Union[Dict[str, torch.Tensor], torch.Tensor]
            Quantum parameters from QFE dict {'rx', 'ry', 'rz'} or PyTorch Tensor.

        Returns
        -------
        Tuple[torch.Tensor, Dict[str, Any]]
            - Quantum feature output tensor of shape (batch_size, num_qubits) or (batch_size, seq_len, num_qubits).
            - Metadata dictionary containing quantum execution metrics.
        """
        t_start = time.perf_counter()

        # Step 1: Execute PyTorch Quantum Layer
        quantum_features = self.quantum_layer(params)

        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)

        # Step 2: Construct metadata dictionary
        metadata: Dict[str, Any] = {
            "device_name": self.device_name,
            "number_of_qubits": self.num_qubits,
            "number_of_layers": self.num_layers,
            "shots": self.shots,
            "circuit_depth": self.circuit_depth,
            "measurement_type": self.measurement_type,
            "entanglement_strategy": self.entanglement_strategy,
            "execution_time_ms": elapsed_ms,
            "trainable_parameter_count": self.weights.numel(),
        }

        logger.debug(
            f"[VariationalQuantumCircuit] Executed VQC on '{self.device_name}' "
            f"| qubits={self.num_qubits} | layers={self.num_layers} | "
            f"out_shape={tuple(quantum_features.shape)} | time={elapsed_ms}ms"
        )

        return quantum_features, metadata

    def __repr__(self) -> str:
        return (
            f"VariationalQuantumCircuit("
            f"num_qubits={self.num_qubits}, "
            f"num_layers={self.num_layers}, "
            f"device_name='{self.device_name}', "
            f"entanglement='{self.entanglement_strategy}'"
            f")"
        )
