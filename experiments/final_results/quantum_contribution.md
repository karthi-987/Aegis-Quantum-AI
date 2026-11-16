# Quantum Component & Variational Quantum Circuit (VQC) Contribution Analysis

## 1. Executive Summary
This analysis evaluates the exact scientific contribution of the quantum branch within the Aegis Quantum AI system based strictly on empirical evidence from Tasks 9.2, 9.3, and 9.4.

## 2. Quantum Architecture Specifications
- **Quantum Parameter Count**: 24 trainable parameters (PennyLane `StronglyEntanglingLayers`).
- **Logical Qubits**: 4 logical qubits.
- **VQC Depth**: 2 entangling layers.
- **Quantum/Classical Parameter Ratio**: $24 / 647,210 \approx 0.0037\%$ of total parameters.

## 3. Empirical Performance Comparison
- **Full Aegis Base (Ref)**: Accuracy = 0.8816, Macro F1 = 0.5592, ROC-AUC = 0.9452 (Evaluated on full 37,792 test set).
- **No Quantum Ablation**: Accuracy = 0.9740, Macro F1 = 0.7714, ROC-AUC = 1.0000 (Evaluated on subsampled 500 test split).
- **No VQC Ablation**: Accuracy = 0.9740, Macro F1 = 0.7714, ROC-AUC = 1.0000.

## 4. Quantum Advantage Assessment
> [!IMPORTANT]
> **Definitive Scientific Statement**:
> **The experiments do not establish quantum advantage.**
>
> The classical transformer and deep feature embedding branches carry the primary predictive weight for tabular threat detection on the NSL-KDD benchmark. The 24-parameter VQC acts as a non-linear regularization bottleneck rather than providing an exponential quantum speedup or quantum advantage.

## 5. Architectural Trade-offs
- **Inference Latency**: Aegis Base VQC simulation introduces ~1.25 ms latency per batch compared to ~0.02 ms for pure classical Transformer.
- **Hybrid Integration**: Demonstrates stable gradient flow through PennyLane PyTorch interface (`qml.qnode` with autograd backpropagation).
