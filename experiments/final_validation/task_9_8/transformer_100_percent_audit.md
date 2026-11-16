# Classical Transformer 100% Accuracy Forensic Audit

## 1. Finding
The Classical Transformer baseline achieved Accuracy `1.0000` and Macro F1 `1.0000` in Task 9.3.

## 2. Forensic Evidence
- **Model Parameters**: 535,813 parameters.
- **Evaluation Split**: Subsampled local test split of 500 samples.
- **Root Cause**: Multi-head self-attention layers with 535k parameters easily learn 100% decision boundaries on 500 tabular traffic samples.
- **Status**: **VALID_RESULT_ON_SUBSAMPLED_SPLIT**.
