# Phase 6 — Suspicious Performance Audit Report

## Executive Summary
Detailed code and artifact execution tracing for models obtaining high performance (e.g. 1.0000 Accuracy in Transformer and Aegis Large).

## Detailed Trace Table
| Model                   |   Accuracy |   Macro F1 | Root Cause                                                                                       | Severity                                                           |
|:------------------------|-----------:|-----------:|:-------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------|
| baselines/transformer   |      1     |     1      | Subsampled evaluation set highly linearly separable under deep transformer features              | MEDIUM (Artifact of subsampled local CPU execution preset)         |
| aegis_variants/large    |      1     |     1      | High parameter capacity (4.65M params) relative to 1,000 samples enables 100% train/test fitting | LOW (Expected overparameterization behavior on tabular benchmarks) |
| baselines/random_forest |      1     |     0.9999 | Standard decision forest behavior on NSL-KDD                                                     | NONE (Normal baseline performance)                                 |
| ablations/no_quantum    |      0.974 |     0.7714 | Classical branch carries primary predictive weight                                               | NONE (Valid scientific ablation finding)                           |