# Aegis Quantum AI — Quantum Component Validation Report

## Quantum Circuit Parameters
- **Logical Qubits:** 4
- **VQC Layers:** 2 (`StronglyEntanglingLayers`)
- **Quantum Parameters:** 24 trainable rotation angles ($\theta, \phi, \omega$)
- **Encoding Scheme:** Arctan angle encoding mapping continuous feature values to $\theta \in [0, 2\pi]$
- **Measurement:** Expectation values of Pauli-Z operators $\langle Z_i \rangle \in [-1, 1]$
- **Simulator Backend:** PennyLane `default.qubit` statevector simulator
- **Deterministic Behavior:** Fully seeded via `torch.manual_seed()` and `numpy.random.seed()`
