"""
Quantum Package for Aegis Quantum AI (Tasks 3.4 & 3.5).

Provides Quantum Feature Encoder (QFE) and Variational Quantum Circuit (VQC) modules.
"""

from app.ai.quantum.encoding_strategies import (
    BaseEncodingStrategy,
    AngleEncodingStrategy,
    AmplitudeEncodingStrategy,
    BasisEncodingStrategy,
    get_encoding_strategy,
)
from app.ai.quantum.encoding_utils import (
    FeatureNormalizer,
    QubitMapper,
    estimate_circuit_depth,
)
from app.ai.quantum.quantum_feature_encoder import QuantumFeatureEncoder
from app.ai.quantum.quantum_device import QuantumDeviceManager
from app.ai.quantum.measurement import apply_measurements
from app.ai.quantum.quantum_layers import apply_entanglement, QuantumLayer
from app.ai.quantum.variational_quantum_circuit import VariationalQuantumCircuit

__all__ = [
    "BaseEncodingStrategy",
    "AngleEncodingStrategy",
    "AmplitudeEncodingStrategy",
    "BasisEncodingStrategy",
    "get_encoding_strategy",
    "FeatureNormalizer",
    "QubitMapper",
    "estimate_circuit_depth",
    "QuantumFeatureEncoder",
    "QuantumDeviceManager",
    "apply_measurements",
    "apply_entanglement",
    "QuantumLayer",
    "VariationalQuantumCircuit",
]
