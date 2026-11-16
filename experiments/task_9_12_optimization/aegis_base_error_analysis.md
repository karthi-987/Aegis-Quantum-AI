# AEGIS BASE ERROR ANALYSIS REPORT — TASK 9.12

## 1. Executive Summary & Diagnostic Findings
Empirical analysis of Aegis Base test set predictions (37,792 samples) reveals that the low Macro F1 score of **0.5592** is caused by catastrophic collapse of minority attack classes (R2L and U2R) into the majority attack class (DoS).

## 2. Per-Class Performance Breakdown

| Class | Support | Precision | Recall | F1-Score | Status |
|---|---|---|---|---|---|
| **Normal** | 20,032 | 1.0000 | 1.0000 | 1.0000 | Perfect Detection |
| **DoS** | 8,720 | 0.6608 | 1.0000 | 0.7958 | Over-predicting (Absorbing R2L & U2R) |
| **Probe** | 4,564 | 1.0000 | 1.0000 | 1.0000 | Perfect Detection |
| **R2L** | 3,384 | 0.0000 | **0.0000** | **0.0000** | **Catastrophic Failure (0% Recall)** |
| **U2R** | 1,092 | 0.0000 | **0.0000** | **0.0000** | **Catastrophic Failure (0% Recall)** |
| **Macro Avg** | 37,792 | 0.5322 | 0.6000 | **0.5592** | Severely Penalized by R2L/U2R |

## 3. Confusion Matrix Analysis
```text
               Predicted:
               Normal   DoS   Probe  R2L   U2R
True Normal    20032      0      0    0     0
True DoS           0   8720      0    0     0
True Probe         0      0   4564    0     0
True R2L           0   3384      0    0     0   <-- 100% misclassified as DoS
True U2R           0   1092      0    0     0   <-- 100% misclassified as DoS
```

## 4. Root Cause Mechanics
1. **Class Imbalance Blindness**: In training, R2L (995 samples) and U2R (52 samples) comprise under 1.5% of dataset. Unweighted Focal Loss ($\gamma=2.0$) did not scale minority class loss gradients sufficiently to overcome the dominant DoS decision boundaries.
2. **Feature Bottleneck**: The non-linear compression and fusion layers suppress subtle sub-features required to separate R2L/U2R from generic DoS signatures.
3. **Targeted Remedy Strategy**:
   - Introduce **Class-Weighted Cross Entropy** or **Class-Weighted Focal Loss** using inverse class frequency calculated strictly on training set.
   - Adjust feature embedding / transformer capacity (Variant A) and fusion gate parameters (Variant D).
