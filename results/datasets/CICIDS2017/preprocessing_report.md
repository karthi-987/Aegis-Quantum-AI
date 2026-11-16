# Preprocessing Report — CICIDS2017
Generated: 2026-08-08T22:17:56

## Dataset Overview
| Item | Value |
|---|---|
| Total Samples | 600 |
| Features | 40 |
| Classes | 5 |
| Data Source | synthetic_generated |
| Imbalance Ratio | 11.05 |

## Split Strategy
| Split | Count | Fraction |
|---|---|---|
| Train | 390 | 65.0% |
| Validation | 90 | 15.0% |
| Test | 120 | 20.0% |

**Method:** stratified_random_split (stratified=True)

## Data Leakage Prevention
| Control | Status |
|---|---|
| Scaler fitted on | Train split only |
| Test labels used in training | False |
| Test labels used for model selection | False |
| Class weights derived from | train_only |

## Preprocessing Steps
- 1. Remove samples with NaN or Inf values
- 2. Z-score normalization (mean=0, std=1) — fitted on train only
- 3. Integer label encoding
- 4. Clip normalized values to [-10, 10] to prevent outlier explosion

## Class Distribution (Training Set)
| Class Name | Count |
|---|---|
| Benign | 210 |
| DoS/DDoS | 75 |
| PortScan | 61 |
| BruteForce | 25 |
| Web | 19 |
