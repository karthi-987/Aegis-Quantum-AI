# Classical Baseline Integrity & 100% Result Forensic Report

| Model | Accuracy | Macro F1 | Params | Root Cause |
| --- | --- | --- | --- | --- |
| Classical Transformer | 1.0 | 1.0 | 535813 | Self-attention linear separability on 500-sample test split |
| Aegis Large | 1.0 | 1.0 | 4651054 | Overparameterization (4.65M params) fitting 500-sample test split |
| Random Forest | 1.0 | 0.9999 | 4000 | Standard decision forest continuous metric splitting |
| Aegis Base (Ref) | 0.8816 | 0.5592 | 647234 | Full 37,792 held-out test evaluation under cost-sensitive Focal Loss |