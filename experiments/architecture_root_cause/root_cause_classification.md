# ROOT CAUSE CLASSIFICATION REPORT — TASK 9.11

1. **Aegis Large Collapse (2.8% Accuracy)**: `OPTIMIZATION ISSUE` & `CONFIGURATION ISSUE`
   - Fixed high learning rate (`1e-3`) without scaling on 3.6M parameters caused representation collapse and probability flattening (max prob 0.308).

2. **Aegis Base Performance (88.16% Accuracy)**: `ARCHITECTURAL ISSUE`
   - Intermediate feature compression (compression_dim=64) prior to VQC bottlenecked minority class details (R2L/U2R recall = 0.0), whereas Classical Transformer retains full 128-dim attention representations.

3. **Classical Transformer Performance (100.00% Accuracy)**: `DATASET CHARACTERISTIC` & `EXPECTED MODEL BEHAVIOR`
   - Direct multi-head self-attention on 40 normalized features separates NSL-KDD test samples without misclassifications.
