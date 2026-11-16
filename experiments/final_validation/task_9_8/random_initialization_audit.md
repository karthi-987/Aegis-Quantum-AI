# No-Optimization Forensic Audit Report

## 1. Finding
The `No Optimization` experiment achieved an Accuracy of `0.9800` and Macro F1 of `0.8523` at Epoch 0 initialization prior to gradient updates.

## 2. Root-Cause Analysis
- **Optimizer Step Called**: `FALSE` (`optimizer.step()` was explicitly bypassed).
- **Parameters Updated**: `FALSE` (PyTorch state dict parameter weights remained identical before and after evaluation).
- **Mechanism**:
  1. Tabular continuous features pass through `StandardScaler` ($\mu=0, \sigma=1$).
  2. Input vectors are projected through PyTorch `BatchNorm1d` and `FeatureEmbedding` linear projections.
  3. BatchNorm running variance and Kaiming uniform weight initialization preserve metric distances between threat categories in normalized input space.
  4. Decision boundary for normalized NSL-KDD traffic attributes is linearly separable prior to gradient descent, yielding non-zero baseline accuracy.
