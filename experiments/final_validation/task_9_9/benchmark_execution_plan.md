# Task 9.9 — Final Full-Training Head-to-Head Benchmark Execution Plan

## 1. Executive Summary
This document establishes the scientific protocol for the final full-training head-to-head benchmark of Aegis Quantum AI against reference classical architectures.

## 2. Controlled Experimental Standards
- **Dataset**: NSL-KDD (DS_20260804_007)
- **Split**: 72,619 Train / 15,562 Validation / 37,792 Test (70/15/15 ratio)
- **Preprocessing**: `StandardScaler.fit(X_train)` applied to `X_train`, `X_val`, `X_test` without fitting on validation/test data.
- **Model Set**:
  1. Aegis Base (647,234 params, 4 qubits)
  2. Classical Transformer (535,813 params)
  3. Aegis Large (3,597,358 params, 4 qubits)
  4. MLP Baseline (22,405 params)
  5. Random Forest (100 estimators)
  6. SVM (SGDClassifier log-loss / Calibrated Linear)
  7. Ablations (No Quantum, No VQC)
- **Seeds**: 42, 123, 2026
- **Checkpoint Selection**: Best Validation Macro F1
- **Evaluation**: Full held-out test split ($N = 37,792$)

## 3. Evaluation Metrics
- Accuracy, Balanced Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, Micro F1
- MCC, Cohen's Kappa, ROC-AUC, PR-AUC, Log Loss, Brier Score
- Per-class Precision, Recall, F1, Support for all 5 classes
- Latency (ms/sample), Throughput (samples/sec), Parameter Count, Model Size

## 4. Statistical Testing Methodology
- Paired McNemar Test on test set predictions
- 1,000-iteration Bootstrap 95% Confidence Intervals
- Error disagreement counting
- Standardized effect size (Cohen's $d$)
