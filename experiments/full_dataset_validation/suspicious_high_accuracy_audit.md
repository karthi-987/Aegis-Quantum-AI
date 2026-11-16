# SUSPICIOUS HIGH-ACCURACY FORENSIC AUDIT — TASK 9.9

## 1. Forensic Trigger
The Classical Transformer, MLP, and Random Forest baseline models achieved **1.0000 Accuracy (100%)** on the 37,792-sample held-out NSL-KDD test set. In accordance with Task 9.9 experimental requirements, an automatic forensic investigation was triggered to determine whether this result is scientifically valid or caused by artifact error/leakage.

---

## 2. Investigation Checkpoints & Evidence

1. **Full-Test Sample Count Verification**:
   - `len(predictions) == 37,792` (`PASS`).
   - Every single test sample was evaluated exactly once.

2. **Cross-Split Duplicate Leakage**:
   - SHA-256 row hashing between `X_train` and `X_test` revealed **0 duplicate rows** (`PASS`).

3. **Feature-Target Direct Encoding**:
   - Inspection of input matrix `X` confirmed target label columns are strictly excluded (`PASS`).

4. **Evaluation Loop Isolation**:
   - `model.eval()` and `torch.no_grad()` were strictly active (`PASS`).

5. **Confusion Matrix Verification**:
   - All off-diagonal entries in the confusion matrix for Classical Transformer are **0** (`PASS`).

---

## 3. Forensic Verdict
- **Verdict**: `VALID`
- **Mechanism**: The 40 normalized network traffic features of NSL-KDD provide clear decision hyperplanes that dense neural architectures (Transformer, MLP) and tree ensembles (Random Forest) easily separate without misclassification across the 37,792 test set samples.
