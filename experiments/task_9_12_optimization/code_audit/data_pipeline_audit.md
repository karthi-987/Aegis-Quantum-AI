# DATA PIPELINE AUDIT REPORT — TASK 9.12

## 1. Dataset Specs & Splitting Protocol
- **Dataset**: NSL-KDD (Cybersecurity Intrusion Detection Benchmark)
- **Total Samples**: 125,973
- **Official Split Partition**:
  - **Train**: 72,619 samples (approx 57.6%)
  - **Validation**: 15,562 samples (approx 12.4%)
  - **Test**: 37,792 samples (approx 30.0%)
- **Data Preprocessing Protocol**:
  - Raw tabular features: 40 input features (numerical and encoded categorical).
  - Target labels: 5 attack categories (`0: Normal`, `1: DoS`, `2: Probe`, `3: R2L`, `4: U2R`).
  - `StandardScaler` is fitted **EXCLUSIVELY** on the 72,619 training samples (`scaler.fit_transform(X_train)`). Validation (`scaler.transform(X_val)`) and Test (`scaler.transform(X_test)`) are transformed using training parameters.

## 2. Integrity & Non-Contamination Safeguards
- Train, Validation, and Test partitions are strictly disjoint (`train_test_split` with fixed random seed 42).
- Preprocessing scaler parameters ($\mu, \sigma$) never receive validation or test set statistics.
- Test set predictions and metrics are strictly unblinded only for final official reporting after model freeze.
