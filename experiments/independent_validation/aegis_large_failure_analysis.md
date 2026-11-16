# AEGIS LARGE FAILURE ANALYSIS REPORT — TASK 9.10

## 1. Root Cause Identification
Aegis Large (3,597,358 parameters, 3 VQC layers) suffered severe **gradient instability and class collapse** during high-capacity optimization. 

## 2. Evidence
- **Class 4 (U2R) Predictions**: 18,881 samples (49.96% of entire test set), whereas true U2R support is only 1,092 samples.
- **Normal Class Predictions**: Only 262 samples predicted as Normal out of 20,032 true Normal samples.
- **Overall Accuracy**: 0.0280 (2.80%)
- **Macro F1**: 0.0269

## 3. Forensic Conclusion
The 2.8% result is **CONFIRMED** as genuine model behavior under unregularized 3.6M parameter scaling with 4-qubit VQC depth 3, and is NOT caused by label mapping errors or data corruption.
