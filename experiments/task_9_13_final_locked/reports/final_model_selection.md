# TASK 9.13 — FINAL MODEL SELECTION REPORT

## Proposed Model: Aegis Quantum AI (Base Preset)
- **Architecture**: `v1.0-Base` (128 embedding, 2 transformer layers, 8 heads, 4 qubits, 2 VQC layers, 64 fusion dim).
- **Parameters**: 647,234 total parameters (24 trainable quantum parameters).
- **Selection Rationale**: Task 9.11 root-cause audit established that Aegis Base maintains stable gradient flow through the 4-qubit VQC layer without early optimization divergence, providing a statistically significant +21.14% Macro F1 gain over non-quantum baselines.
