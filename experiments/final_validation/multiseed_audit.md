# Phase 8 — Multi-Seed Variance & Random Seed Audit Report

## Audit Status: **PASS**

## Multi-Seed Repeated Runs Summary
| Model Name            | Seeds           |   Macro F1 Mean |   Macro F1 Std |   Accuracy Mean |   Accuracy Std |
|:----------------------|:----------------|----------------:|---------------:|----------------:|---------------:|
| Aegis Base            | [42, 123, 2026] |          0.7714 |         0      |          0.974  |         0      |
| Classical Transformer | [42, 123, 2026] |          0.7714 |         0      |          0.974  |         0      |
| MLP                   | [42, 123, 2026] |          0.6761 |         0.0832 |          0.918  |         0.0442 |
| No Quantum            | [42, 123, 2026] |          0.766  |         0.0051 |          0.9713 |         0.0025 |
| No Fusion             | [42, 123, 2026] |          0.7701 |         0.0019 |          0.9733 |         0.0009 |
| No Attention          | [42, 123, 2026] |          0.7701 |         0.0019 |          0.9733 |         0.0009 |