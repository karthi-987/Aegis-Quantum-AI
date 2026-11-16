# AEGIS QUANTUM AI — CODE FORENSIC AUDIT REPORT

## 1. Executive Summary
This audit inspects the complete codebase for Aegis Quantum AI and classical reference architectures. All model parameter counts, layers, attention mechanisms, quantum circuits, preprocessing routines, and evaluation loops are documented directly from authoritative source code.

---

## 2. Model Architectures & Parameter Inventories

### Classical Transformer (`TransformerBaseline`)
- **Source File**: `scripts/run_task9_3_experiments.py`
- **Architecture**: 2 Transformer Encoder Layers (`nn.TransformerEncoderLayer`)
- **Embedding Dimension**: 128
- **Attention Heads**: 8
- **Feed-Forward Dimension**: 512
- **Dropout Rate**: 0.1
- **Normalization**: LayerNorm (`nn.LayerNorm(128)`)
- **Classifier**: Linear (`128 -> 5`)
- **Total Parameters**: 535,813

### Aegis Quantum AI Presets (`app/ai/model/aegis_quantum_ai.py`)
- **Small Preset**:
  - Embedding dim: 64, Transformer layers: 1, Heads: 4
  - Qubits: 4, VQC depth: 1, Trainable Quantum Params: 12
  - Classical params: 100,710
- **Base Preset**:
  - Embedding dim: 128, Transformer layers: 2, Heads: 8
  - Qubits: 4, VQC depth: 2, Trainable Quantum Params: 24
  - Classical params: 647,234
- **Large Preset**:
  - Embedding dim: 256, Transformer layers: 3, Heads: 8
  - Qubits: 4, VQC depth: 3, Trainable Quantum Params: 36
  - Classical params: 3,597,358
- **Research Preset**:
  - Embedding dim: 512, Transformer layers: 4, Heads: 16
  - Qubits: 4, VQC depth: 4, Trainable Quantum Params: 48
  - Classical params: 14,210,000

---

## 3. Quantum Branch & VQC Integration
- **Quantum Device**: PennyLane `default.qubit` CPU simulator.
- **Qubit Count**: 4 logical qubits across all presets for tractable classical simulation.
- **Quantum Encoding**: Angle embedding into Single-Qubit RX/RY gates + CNOT entanglement + RY rotation layers.
- **Gradient Calculation**: Parameter-shift rule / backpropagation.
- **Quantum-Classical Boundary**: Output expectation values are projected via Residual Hybrid Fusion (`ResidualHybridFusion`) and Threat Attention Refinement (`ThreatAttentionRefinement`) into the final ITCH classifier MLP.

---

## 4. Preprocessing & Data Loading Hygiene
- **Loader**: `CybersecurityDatasetLoader` (`app/experiments/dataset_loader.py`)
- **Scaler**: `sklearn.preprocessing.StandardScaler`
- **Isolation Guarantee**: `StandardScaler.fit(X_train)` executed strictly on training split. `X_val` and `X_test` transformed via fitted scaler.
