"""
Quantum Measurement Layer for Aegis Quantum AI (Task 3.5).

Provides measurement operations for extracting classical expectations from quantum circuits.
"""

from typing import List, Union
import pennylane as qml


def apply_measurements(
    wires: Union[range, List[int]],
    measurement_type: str = "pauliz",
) -> List[qml.measurements.MeasurementProcess]:
    """
    Constructs PennyLane measurement processes across logical qubits.

    Supported Measurement Types:
    - 'pauliz' (default): Returns expectation value <PauliZ> in [-1.0, 1.0] per qubit.
    - 'paulix': Returns expectation value <PauliX> in [-1.0, 1.0] per qubit.
    - 'pauliy': Returns expectation value <PauliY> in [-1.0, 1.0] per qubit.
    - 'probs': Returns computational basis state probabilities (interface ready).

    Parameters
    ----------
    wires : Union[range, List[int]]
        List or range of logical qubit wire indices.
    measurement_type : str, default='pauliz'
        Measurement operator type.

    Returns
    -------
    List[qml.measurements.MeasurementProcess]

    Raises
    ------
    ValueError
        If measurement_type is unsupported.
    """
    m_type = measurement_type.strip().lower()

    if m_type == "pauliz":
        return [qml.expval(qml.PauliZ(w)) for w in wires]
    elif m_type == "paulix":
        return [qml.expval(qml.PauliX(w)) for w in wires]
    elif m_type == "pauliy":
        return [qml.expval(qml.PauliY(w)) for w in wires]
    elif m_type == "probs":
        return [qml.probs(wires=wires)]
    else:
        raise ValueError(
            f"Unsupported measurement_type '{measurement_type}'. Allowed options: 'pauliz', 'paulix', 'pauliy', 'probs'."
        )
