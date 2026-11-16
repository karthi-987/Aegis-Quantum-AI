# Appendix

## Appendix A: Complete Hyperparameter Configuration

| Hyperparameter | Value | Description |
|---|---|---|
| Optimizer | AdamW | Adaptive gradient optimizer |
| Learning Rate | 0.0003 | Initial LR |
| Weight Decay | 0.0001 | L2 regularisation |
| Batch Size | 256 | Samples per gradient step |
| Epochs | 50 | Maximum training epochs |
| Early Stopping Patience | 10 | Epochs without improvement |
| LR Scheduler | CosineAnnealingLR | Learning rate decay |
| Embedding Dimension | 128 | Compressed feature size |
| Transformer Heads | 4 | Multi-head attention heads |
| FF Dimension | 256 | Feed-forward network width |
| Dropout | 0.1 | Regularisation dropout rate |
| Quantum Qubits | 8 | PQC qubit count |
| VQC Layers | 2 | Parametrised variational layers |
| Quantum Backend | default.qubit | PennyLane simulation backend |
| Focal Loss γ | 2.0 | Focal weighting exponent |
| Activation | GELU | Classical network activation |

## Appendix B: Dataset Statistics

| Dataset | Samples | Features | Classes | Imbalance Ratio |
|---|---|---|---|---|
| CIC-IDS2017 | 2,830,743 | 80 | 14 | 84.4:1 |
| UNSW-NB15 | 2,540,044 | 49 | 10 | 8.7:1 |
| NSL-KDD | 125,973 | 41 | 5 | 3.5:1 |
| TON_IoT | 461,043 | 44 | 10 | 12.3:1 |

**Preprocessing pipeline:**
1. Remove infinite/NaN values (median imputation)
2. Z-score normalisation per feature
3. Label encoding (integer class IDs)
4. Stratified 80/10/10 train/val/test split
5. Oversampling (SMOTE) for classes < 1% prevalence (training only)

## Appendix C: Quantum Circuit Description

The 8-qubit Parameterised Quantum Circuit (PQC) is structured as follows:

### C.1 Encoding Layer
```
For each qubit i (i = 1,...,8):
    Apply Rᵧ(hᵢ) — angle encoding of compressed feature hᵢ
```

### C.2 Variational Layers (×2)
```
For each layer l (l = 1,...,2):
    For each qubit i:
        Apply Rₓ(θˡᵢ,₀) · Rᵧ(θˡᵢ,₁) · R_z(θˡᵢ,₂)
    Entanglement:
        For i = 1,...,7:
            Apply CNOT(control=i, target=i+1)
```

### C.3 Measurement
```
For each qubit i (i = 1,...,8):
    qᵢ = ⟨ψ(θ)|Ẑᵢ|ψ(θ)⟩  ∈ [-1, +1]
Output: q = [q₁, q₂, ..., q_8] ∈ ℝ^8
```

**Total PQC parameters:** 48 trainable rotation angles
**Gradient method:** Parameter-shift rule (hardware-compatible)

## Appendix D: Software and Hardware Environment

| Item | Specification |
|---|---|
| OS | Windows 11 / Linux |
| Python | 3.11+ |
| PyTorch | 2.3.0 |
| PennyLane | 0.38.0 |
| scikit-learn | 1.4.0 |
| SHAP | 0.45.0 |
| LIME | 0.2.0 |
| NumPy | 1.26.0 |
| Matplotlib | 3.8.0 |

## Appendix E: Abbreviations

| Abbreviation | Expansion |
|---|---|
| AUC | Area Under the Curve |
| CV | Cross-Validation |
| DDoS | Distributed Denial of Service |
| DoS | Denial of Service |
| F1 | F1-score (harmonic mean of Precision and Recall) |
| IDS | Intrusion Detection System |
| IoT | Internet of Things |
| LIME | Local Interpretable Model-Agnostic Explanations |
| MHA | Multi-Head Attention |
| MLP | Multi-Layer Perceptron |
| NISQ | Noisy Intermediate-Scale Quantum |
| PQC | Parameterised Quantum Circuit |
| PR-AUC | Precision-Recall Area Under Curve |
| QML | Quantum Machine Learning |
| ROC | Receiver Operating Characteristic |
| SHAP | SHapley Additive exPlanations |
| VQA | Variational Quantum Algorithm |
| VQC | Variational Quantum Circuit |
| XAI | Explainable Artificial Intelligence |
