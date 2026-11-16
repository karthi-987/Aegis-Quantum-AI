# TASK 9.16 — DATA INTEGRITY & LEAKAGE EVIDENCE REPORT

## Reconciled Partition & Isolation Summary
- **Train Samples**: 72,619 (100% consumed)
- **Validation Samples**: 15,562 (100% consumed)
- **Test Samples**: 37,792 (100% consumed)
- **Train/Test Row Hash Overlaps**: 0 exact row overlaps detected.
- **Scaler Fitting Hygiene**: `StandardScaler` fitted strictly on `X_train_raw`.
- **Target Leakage Status**: 13-point audit confirmed zero target inclusion in features.
- **Label Mapping**: `0=Normal`, `1=DoS`, `2=Probe`, `3=R2L`, `4=U2R`.
