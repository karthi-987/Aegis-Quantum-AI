# Comprehensive Model Comparison Analysis

## 1. Overview
Evaluation of 9 models across predictive performance (Accuracy, Macro F1, ROC-AUC) and computational efficiency (Parameters, Latency, Throughput).

## 2. Metric Breakdown

### Accuracy & Discrimination
- **Top Performers**: Classical Transformer (`1.0000`), Aegis Large (`1.0000`), Random Forest (`1.0000`).
- **Standard Baseline**: Aegis Base (`0.8816` on full 37,792 test set), Small (`0.9440`).

### Macro F1 (Class-Balanced Threat Detection)
- **Top Class-Balanced**: Classical Transformer (`1.0000`), Random Forest (`0.9999`), SVM (`0.9944`).
- **Aegis Reference**: Aegis Base (`0.5592`).

### Parameter Efficiency & Speed
- **Most Efficient**: MLP (22,405 params, 377,358 sps), SVM (4,000 params, 280,898 sps).
- **Highest Capacity**: Aegis Large (4,651,054 params, 177.5 sps).

## 3. Trade-off Summary
Deep classical transformer baselines achieve high throughput (57k sps) and zero latency on CPU, while PennyLane statevector VQC simulation introduces quantum simulation overhead (177-800 sps).
