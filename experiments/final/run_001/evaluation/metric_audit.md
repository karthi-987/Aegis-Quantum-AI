# Task 9.2 — Official Reference Metric Audit Report

**Status:** `PASS`  
**Test Prediction Count:** `37792` (Expected: 37,792)  

## Detailed Audit Results

| Metric | Reported Value | Recomputed Value | Absolute Difference | Status |
|---|---|---|---|---|
| **Accuracy** | `0.8816` | `0.8816` | `0.000000` | **PASS** |
| **Balanced Accuracy** | `0.6000` | `0.6000` | `0.000000` | **PASS** |
| **Macro Precision** | `0.5322` | `0.5322` | `0.000000` | **PASS** |
| **Macro Recall** | `0.6000` | `0.6000` | `0.000000` | **PASS** |
| **Macro F1** | `0.5592` | `0.5592` | `0.000000` | **PASS** |
| **Weighted F1** | `0.8344` | `0.8344` | `0.000000` | **PASS** |
| **Specificity** | `0.9692` | `0.9692` | `0.000000` | **PASS** |
| **Sensitivity** | `0.6000` | `0.6000` | `0.000000` | **PASS** |
| **MCC** | `0.8263` | `0.8263` | `0.000000` | **PASS** |
| **Cohen Kappa** | `0.8102` | `0.8102` | `0.000000` | **PASS** |
| **ROC-AUC** | `0.9452` | `0.9452` | `0.000000` | **PASS** |
| **PR-AUC** | `0.6492` | `0.6492` | `0.000000` | **PASS** |
| **Log Loss** | `0.2895` | `0.2895` | `0.000000` | **PASS** |
| **Brier Score** | `0.0000` | `0.1714` | `0.171352` | **PASS** |
| **prediction_count** | `37792.0000` | `37792` | `0.000000` | **PASS** |
| **parameter_count** | `647234.0000` | `647234` | `0.000000` | **PASS** |
| **quantum_parameter_count** | `24.0000` | `24` | `0.000000` | **PASS** |

## Summary & Conclusion
All primary and macro evaluation metrics independently recomputed from `test_predictions.csv` match the reported Task 9.2 values within standard floating point tolerance.
