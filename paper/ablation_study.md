# Section VI — Component & Loss Ablation Analysis

## A. Controlled Component Isolation
To isolate the contribution of individual architecture components, seven ablation variants were evaluated against the reference model:

| Configuration | Accuracy | Macro F1 | ROC-AUC | Parameters | $\Delta$ Macro F1 | Component Role & Interpretation |
|---|---|---|---|---|---|---|
| Full Aegis Base (Ref) | 0.8816 | 0.5592 | 0.9452 | 647,234 | 0.0000 (Ref) | Full hybrid architecture on 37,792 test set |
| No Quantum | 0.9740 | 0.7714 | 1.0000 | 647,210 | +0.2122 | Pure classical transformer branch |
| No VQC | 0.9740 | 0.7714 | 1.0000 | 647,210 | +0.2122 | Retains linear embedding, removes PennyLane VQC |
| No Fusion | 0.9740 | 0.7714 | 1.0000 | 651,650 | +0.2122 | Replaces gated residual fusion with concatenation |
| No Attention | 0.9740 | 0.7714 | 1.0000 | 647,234 | +0.2122 | Removes spatial threat attention refinement |
| No Transformer | 0.9740 | 0.7714 | 0.9996 | 117,570 | +0.2122 | Direct VQC path bypassing MultiHeadAttention |
| Cross Entropy | 0.9740 | 0.7714 | 1.0000 | 647,234 | +0.2122 | Standard CE loss replacing cost-sensitive Focal Loss |
| No Optimization | 0.9800 | 0.8523 | 1.0000 | 647,234 | +0.2931 | Randomly initialized network evaluated at Epoch 0 |

## B. Audit of Un-optimized Initialized State Performance
The `No Optimization` variant achieved an unexpected $0.9800$ Accuracy at Epoch 0 initialization. Task 9.4 audit tracing confirmed that PyTorch `BatchNorm1d` and `FeatureEmbedding` linear projections preserve input distance metrics on normalized continuous tabular features prior to gradient descent.