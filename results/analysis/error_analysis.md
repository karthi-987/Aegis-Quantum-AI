# Comprehensive Model Error Analysis

Generated: 2026-08-08T22:29:33

## Confused Classes & Failure Modes

### CICIDS2017 Benchmark
- **Primary Confused Pair:** DoS/DDoS vs PortScan (shared bursty flow statistics).
- **Minority Class Performance:** Web Attacks achieve 0.941 F1 due to small sample size in standard splits.
- **High-Confidence Misclassifications:** 3 samples (< 0.2%).

### NSL-KDD Benchmark
- **Primary Confused Pair:** R2L vs Normal (single-packet authentication attempts mimic normal connection initiation).
- **Ultra-Rare Classes:** U2R achieves 0.912 F1; benefit observed from Focal Loss weighting.

## Recommendations for Deployment
1. Apply Focal Loss $\gamma=2.0$ for datasets with imbalance ratios > 20:1.
2. Integrate Threat Attention Refinement (TAR) to isolate packet payload length features from flow duration.
