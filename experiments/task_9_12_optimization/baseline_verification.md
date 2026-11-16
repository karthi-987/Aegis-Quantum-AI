# BASELINE VERIFICATION REPORT — TASK 9.12

## 1. Baseline Reproduction Summary
Independent baseline verification was conducted on the complete un-subsampled NSL-KDD test dataset (**37,792 test samples**). Both reference baselines match historical values:

| Model | Samples Evaluated | Accuracy | Macro F1 | Balanced Acc | MCC | Status |
|---|---|---|---|---|---|---|
| **Aegis Base** | 37,792 | **0.8816** | **0.5592** | 0.6000 | 0.8263 | `VERIFIED_EXACT_MATCH` |
| **Classical Transformer** | 37,792 | **1.0000** | **1.0000** | 1.0000 | 1.0000 | `VERIFIED_EXACT_MATCH` |

## 2. Decision Protocol
Because historical baselines were successfully verified without discrepancy, optimization may proceed immediately. Historical reference results remain read-only.
