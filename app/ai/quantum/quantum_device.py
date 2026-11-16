"""
Quantum Device Manager for Aegis Quantum AI (Task 3.5).

Abstracts quantum hardware and simulator device creation for PennyLane circuits.
"""

from typing import Optional, Any
import pennylane as qml
import torch
from app.core.logging import logger


class QuantumDeviceManager:
    """
    Quantum Device Manager.

    Factory class for instantiating PennyLane quantum devices (simulators and physical hardware).

    Supported Devices:
    - 'default.qubit'   : Pure Python state-vector simulator (default)
    - 'lightning.qubit' : High-performance C++ state-vector simulator
    - 'ibm_quantum'     : IBM Quantum hardware interface (future placeholder)
    - 'aws_braket'      : AWS Braket quantum hardware interface (future placeholder)

    Parameters
    ----------
    device_name : str, default='default.qubit'
        Identifier of the target quantum device.
    num_qubits : int, default=8
        Number of logical qubits.
    shots : Optional[int], default=None
        Number of measurement shots (None for exact analytic expectation values).
    seed : Optional[int], default=None
        Random seed for stochastic shot simulation reproducibility.
    """

    SUPPORTED_DEVICES = {"default.qubit", "lightning.qubit", "ibm_quantum", "aws_braket"}

    def __init__(
        self,
        device_name: str = "default.qubit",
        num_qubits: int = 8,
        shots: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        if not isinstance(num_qubits, int) or num_qubits <= 0:
            raise ValueError(f"num_qubits must be a positive integer, got {num_qubits}.")

        device_clean = device_name.strip().lower()
        if device_clean not in self.SUPPORTED_DEVICES:
            raise ValueError(
                f"Unsupported device_name '{device_name}'. Allowed: {sorted(list(self.SUPPORTED_DEVICES))}."
            )

        if shots is not None and (not isinstance(shots, int) or shots <= 0):
            raise ValueError(f"shots must be a positive integer or None, got {shots}.")

        self.device_name = device_clean
        self.num_qubits = num_qubits
        self.shots = shots
        self.seed = seed

    def create_device(self) -> qml.Device:
        """
        Instantiates and returns the configured PennyLane quantum device.

        Returns
        -------
        qml.Device
            Configured PennyLane device instance.

        Raises
        ------
        NotImplementedError
            If a cloud hardware device is selected without installed provider plugins.
        """
        if self.device_name in ("default.qubit", "lightning.qubit"):
            kwargs: dict = {"wires": self.num_qubits, "shots": self.shots}
            if self.seed is not None and self.device_name == "default.qubit":
                kwargs["seed"] = self.seed

            try:
                dev = qml.device(self.device_name, **kwargs)
                logger.debug(f"[QuantumDeviceManager] Created device '{self.device_name}' with {self.num_qubits} qubits.")
                return dev
            except Exception as exc:
                if self.device_name == "lightning.qubit":
                    logger.warning("[QuantumDeviceManager] lightning.qubit unavailable, falling back to default.qubit.")
                    return qml.device("default.qubit", wires=self.num_qubits, shots=self.shots)
                raise exc

        elif self.device_name == "ibm_quantum":
            raise NotImplementedError(
                "IBM Quantum hardware integration requires pennylane-qiskit plugin and IBMQ API credentials. "
                "Use 'default.qubit' or 'lightning.qubit' for simulation."
            )

        elif self.device_name == "aws_braket":
            raise NotImplementedError(
                "AWS Braket quantum integration requires pennylane-braket plugin and AWS credentials. "
                "Use 'default.qubit' or 'lightning.qubit' for simulation."
            )

        else:
            raise ValueError(f"Unknown device: {self.device_name}")

    def __repr__(self) -> str:
        return (
            f"QuantumDeviceManager("
            f"device_name='{self.device_name}', "
            f"num_qubits={self.num_qubits}, "
            f"shots={self.shots}"
            f")"
        )
