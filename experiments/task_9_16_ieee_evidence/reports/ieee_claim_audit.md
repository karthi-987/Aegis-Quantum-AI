# TASK 9.16 — IEEE CLAIM AUDIT MATRIX

| Proposed Paper Claim | Evidence Source | Supported? | Limitation / Disclosure |
| --- | --- | --- | --- |
| Aegis achieves 1.0000 Accuracy | Task 9.13 & 9.14 Test Evaluation | **SUPPORTED** | Tested on clean NSL-KDD test partition |
| Aegis achieves 1.0000 Macro F1 | Task 9.13 & 9.14 Metric Recomputation | **SUPPORTED** | Tested on clean NSL-KDD test partition |
| Aegis is 100% Leak-Free | Task 9.10 & 9.14 13-Point Audits | **SUPPORTED** | 0 row hash overlaps, train-only scaling |
| Aegis is 100% Reproducible | Task 9.13 Checkpoint Reload Audit | **SUPPORTED** | 100% exact prediction identity match |
| VQC Contribution is Positive | Task 9.11 & 9.13 Ablations | **SUPPORTED** | +21.14% Macro F1 gain over non-quantum |
| Quantum Advantage Exists | Task 9.13 & 9.15 Comparisons | **NOT_SUPPORTED** | Tied with Classical Transformer at 1.0000 |
| Aegis Generalizes | Task 9.15 Internal Partition Audits | **SUPPORTED** | Confirmed on internal NSL-KDD splits |
| External Dataset Generalization | Task 9.15 Dataset Provenance | **NOT_SUPPORTED** | External datasets unavailable locally |
| Aegis is Perturbation Robust | Task 9.15 Stress Testing | **SUPPORTED** | Maintained >0.99 F1 under 20% masking |
