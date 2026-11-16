# Chapter 3: Methodology

## 3.1 Overview

The Aegis Quantum AI framework is a hybrid quantum-classical neural network for
network intrusion detection. Figure 1 (System Architecture) shows the end-to-end
data flow. The pipeline consists of five modules:

1. **Dataset Ingestion & Preprocessing**
2. **Adaptive Feature Compression**
3. **Classical Transformer Encoder**
4. **Variational Quantum Circuit (VQC)**
5. **Quantum-Classical Attention Fusion & Classifier**

## 3.2 Dataset Ingestion and Preprocessing

Raw network flow PCAP files or pre-extracted CSV features are loaded and
normalised using Z-score standardisation (mean=0, std=1 per feature). Categorical
labels are integer-encoded. Data is split 80% / 10% / 10% (train / validation /
test) with stratified sampling to preserve class ratios. Five-fold
cross-validation is applied for statistical validity.

## 3.3 Adaptive Feature Compression

High-dimensional flow feature vectors **x** ∈ ℝᵈ (d up to 80 features) are
projected to a compact embedding **h** ∈ ℝ^128 via a two-layer MLP with
residual connection and Layer Normalisation:

```
h = LN(W₂ · σ(W₁x + b₁) + b₂ + x_proj)
```

where σ is GELU activation and x_proj is a linear shortcut projection. This
module reduces dimensionality while preserving discriminative structure, and
produces the 8-dimensional quantum-compatible input.

## 3.4 Classical Transformer Encoder

The compressed embedding is processed by a 4-head multi-head self-attention
Transformer encoder block with feed-forward dimension 256 and dropout 0.1.
The self-attention mechanism computes global pairwise relationships:

```
Attention(Q,K,V) = softmax(QKᵀ / √d_k) · V
```

The Transformer output **c** ∈ ℝ^128 captures sequential and relational
patterns in the feature space.

## 3.5 Variational Quantum Circuit (VQC)

The 8-qubit PQC operates as follows:

**Encoding:** Compressed features are angle-encoded into qubit rotations:
```
|ψ_enc⟩ = ⊗ᵢ Rᵧ(hᵢ)|0⟩
```

**Variational Layers (2 layers):** Each layer applies parametrised
Rₓ, Rᵧ, R_z rotations followed by a linear CNOT entanglement ladder:
```
CNOT₁₂ · CNOT₂₃ · ... · CNOT_(n-1)n
```

**Measurement:** Pauli-Z expectation values are measured on all qubits:
```
qᵢ = ⟨ψ(θ)|Ẑᵢ|ψ(θ)⟩
```

producing a quantum feature vector **q** ∈ ℝ^8.

Gradients are computed via the parameter-shift rule, compatible with real
quantum hardware and the PennyLane `default.qubit` simulator.

## 3.6 Quantum-Classical Attention Fusion

Quantum vector **q** and classical encoder output **c** are fused via a
learned gating mechanism:

```
α = sigmoid(W_g · [c ; q])
f = α ⊙ c + (1−α) ⊙ q
```

This gating allows the network to dynamically balance quantum and classical
contributions based on the input, adapting to regimes where quantum features
are more or less informative.

## 3.7 Threat Classifier Head

The fused representation **f** is passed through a two-layer MLP:
```
ŷ = softmax(W₂ · ReLU(W₁f + b₁) + b₂)
```

Focal loss is applied to handle class imbalance:
```
FL(pₜ) = −αₜ(1−pₜ)^γ log(pₜ),  γ=2, αₜ=1/class_freq
```

## 3.8 Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning Rate | 0.0003 |
| Weight Decay | 0.0001 |
| Batch Size | 256 |
| Epochs | 50 |
| LR Scheduler | CosineAnnealingLR |
| Quantum Qubits | 8 |
| VQC Layers | 2 |
| Embedding Dim | 128 |
| Transformer Heads | 4 |
| FF Dim | 256 |
| Dropout | 0.1 |

Early stopping with patience=10 is applied on validation macro F1.

## 3.9 Explainability Modules

**SHAP** (SHapley Additive exPlanations) computes global feature importance
by marginalising each feature's contribution across the training distribution.
TreeExplainer (for baselines) and GradientExplainer (for Aegis) are used.

**LIME** (Local Interpretable Model-Agnostic Explanations) fits a linear
surrogate locally around each test sample to produce per-sample attributions.

Both modules are integrated into the Aegis inference pipeline and produce
structured JSON explanations alongside each prediction.

## 3.10 Evaluation Protocol

- **Metrics:** Accuracy, Balanced Accuracy, Macro Precision, Recall, F1,
  ROC-AUC, PR-AUC, Inference Latency, VRAM usage.
- **Statistical Tests:** Paired t-test and Wilcoxon signed-rank test across
  5-fold CV results (Demšar 2006 protocol).
- **Ablation Study:** Systematic removal of each component to quantify
  individual contributions.
- **Hardware Benchmarks:** Latency, memory, throughput profiling.
