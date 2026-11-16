"""
Parameterized Quantum Circuit Layers & QuantumLayer Module for Aegis Quantum AI (Task 3.5).

Implements Strongly Entangling Variational Quantum Circuits (VQC) and PyTorch integration layers.
"""

from typing import Dict, List, Optional, Tuple, Union
import pennylane as qml
import torch
import torch.nn as nn

from app.ai.quantum.measurement import apply_measurements
from app.ai.quantum.quantum_device import QuantumDeviceManager
from app.core.logging import logger


def apply_entanglement(wires: Union[range, List[int]], strategy: str = "ring") -> None:
    """
    Applies multi-qubit CNOT entangling gate topology.

    Strategies:
    - 'ring' (default): CNOT from qubit i to (i + 1) % N (closed loop)
    - 'linear': CNOT from qubit i to i + 1 for 0 <= i < N-1 (open line)
    - 'full': CNOT between all unique qubit pairs (i, j) where i != j

    Parameters
    ----------
    wires : Union[range, List[int]]
        List or range of logical qubit wires.
    strategy : str, default='ring'
        Entanglement strategy identifier.
    """
    n_qubits = len(wires)
    strat = strategy.strip().lower()

    if n_qubits < 2:
        return

    if strat == "ring":
        for i in range(n_qubits):
            q_control = wires[i]
            q_target = wires[(i + 1) % n_qubits]
            qml.CNOT(wires=[q_control, q_target])

    elif strat == "linear":
        for i in range(n_qubits - 1):
            q_control = wires[i]
            q_target = wires[i + 1]
            qml.CNOT(wires=[q_control, q_target])

    elif strat == "full":
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                qml.CNOT(wires=[wires[i], wires[j]])

    else:
        raise ValueError(f"Invalid entanglement_strategy '{strategy}'. Allowed: 'ring', 'linear', 'full'.")


class QuantumLayer(nn.Module):
    """
    PyTorch-integrated Quantum Layer.

    Wraps a PennyLane QNode into a PyTorch nn.Module.

    Parameters
    ----------
    num_qubits : int, default=8
        Number of logical qubits.
    num_layers : int, default=2
        Number of variational quantum circuit layers.
    device_name : str, default='default.qubit'
        Quantum simulator or hardware device identifier.
    shots : Optional[int], default=None
        Number of measurement shots.
    entanglement_strategy : str, default='ring'
        Entanglement topology ('ring', 'linear', 'full').
    measurement_type : str, default='pauliz'
        Measurement process type ('pauliz', 'paulix', 'pauliy').
    seed : Optional[int], default=None
        Random seed for device initialization.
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
        self.device_name = device_name
        self.shots = shots
        self.entanglement_strategy = entanglement_strategy
        self.measurement_type = measurement_type
        self.seed = seed

        # Device Manager
        self.dev_manager = QuantumDeviceManager(
            device_name=device_name,
            num_qubits=num_qubits,
            shots=shots,
            seed=seed,
        )
        self.dev = self.dev_manager.create_device()

        # Trainable Variational Quantum Weights: shape (num_layers, num_qubits, 3) for Rx, Ry, Rz rotations
        self.weights = nn.Parameter(
            torch.randn(num_layers, num_qubits, 3, dtype=torch.float32) * 0.1
        )

        # Build reusable PennyLane QNode
        self.qnode = self._build_qnode()

    def _build_qnode(self):
        """Constructs the PennyLane QNode with PyTorch autograd interface."""

        wires = list(range(self.num_qubits))
        ent_strategy = self.entanglement_strategy
        m_type = self.measurement_type

        @qml.qnode(self.dev, interface="torch", diff_method="best")
        def circuit(rx_angles, ry_angles, rz_angles, weights):
            # Step 1: Angle Embedding (Encoding features onto qubits)
            for i in range(self.num_qubits):
                qml.RX(rx_angles[i], wires=i)
                qml.RY(ry_angles[i], wires=i)
                qml.RZ(rz_angles[i], wires=i)

            # Step 2: Strongly Entangling Variational Layers
            for layer_idx in range(self.num_layers):
                for i in range(self.num_qubits):
                    qml.RX(weights[layer_idx, i, 0], wires=i)
                    qml.RY(weights[layer_idx, i, 1], wires=i)
                    qml.RZ(weights[layer_idx, i, 2], wires=i)

                # Entanglement block
                apply_entanglement(wires, strategy=ent_strategy)

            # Step 3: Measurement Layer
            return apply_measurements(wires, measurement_type=m_type)

        return circuit

    def forward(
        self,
        params: Union[Dict[str, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """
        Forward pass for QuantumLayer.

        Parameters
        ----------
        params : Union[Dict[str, torch.Tensor], torch.Tensor]
            - If Dict: Contains 'rx', 'ry', 'rz' parameter tensors of shape (batch_size, seq_len, num_qubits) or (batch_size, num_qubits).
            - If Tensor: Feature tensor of shape (batch_size, seq_len, num_qubits) or (batch_size, num_qubits).

        Returns
        -------
        torch.Tensor
            Quantum feature expectation tensor of shape (batch_size, num_qubits) or (batch_size, seq_len, num_qubits).
        """
        if isinstance(params, dict):
            rx_tensor = params.get("rx")
            ry_tensor = params.get("ry", rx_tensor * 0.5)
            rz_tensor = params.get("rz", rx_tensor * 0.25)
        elif isinstance(params, torch.Tensor):
            rx_tensor = params
            ry_tensor = params * 0.5
            rz_tensor = params * 0.25
        else:
            raise TypeError(f"Expected params to be a dict or torch.Tensor, got {type(params).__name__}.")

        # Determine batch and sequence dimensions
        is_3d = rx_tensor.dim() == 3
        if is_3d:
            batch_size, seq_len, n_q = rx_tensor.shape
        elif rx_tensor.dim() == 2:
            batch_size, n_q = rx_tensor.shape
            seq_len = 1
            rx_tensor = rx_tensor.unsqueeze(1)
            ry_tensor = ry_tensor.unsqueeze(1)
            rz_tensor = rz_tensor.unsqueeze(1)
        else:
            raise ValueError(f"Expected 2D or 3D input tensor, got shape {tuple(rx_tensor.shape)}.")

        if n_q != self.num_qubits:
            raise ValueError(f"Qubit count mismatch: expected num_qubits={self.num_qubits}, got {n_q}.")

        # Execute QNode over batch and sequence dimensions
        results_list = []
        for b in range(batch_size):
            seq_results = []
            for s in range(seq_len):
                rx_b = rx_tensor[b, s]
                ry_b = ry_tensor[b, s]
                rz_b = rz_tensor[b, s]

                q_out = self.qnode(rx_b, ry_b, rz_b, self.weights)

                # Ensure tensor stack format
                if isinstance(q_out, (tuple, list)):
                    q_out = torch.stack([torch.as_tensor(val, dtype=torch.float32) for val in q_out])
                else:
                    q_out = torch.as_tensor(q_out, dtype=torch.float32)

                seq_results.append(q_out)

            results_list.append(torch.stack(seq_results, dim=0))

        output = torch.stack(results_list, dim=0)  # (batch_size, seq_len, num_qubits)

        if not is_3d:
            output = output.squeeze(1)  # (batch_size, num_qubits)

        return output

    def __repr__(self) -> str:
        return (
            f"QuantumLayer("
            f"num_qubits={self.num_qubits}, "
            f"num_layers={self.num_layers}, "
            f"device_name='{self.device_name}', "
            f"entanglement_strategy='{self.entanglement_strategy}'"
            f")"
        )
