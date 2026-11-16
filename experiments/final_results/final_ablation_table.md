# Final Component Ablation Table

| Configuration         |   Accuracy |   Macro F1 |   ROC-AUC |   Parameters | Δ Macro F1   | Interpretation                                                       |
|:----------------------|-----------:|-----------:|----------:|-------------:|:-------------|:---------------------------------------------------------------------|
| Full Aegis Base (Ref) |     0.8816 |     0.5592 |    0.9452 |       647234 | 0.0000 (Ref) | Full hybrid quantum-classical architecture (37k held-out test)       |
| No Quantum            |     0.974  |     0.7714 |    1      |       647210 | +0.2122      | Classical transformer branch evaluated on subsampled local set       |
| No VQC                |     0.974  |     0.7714 |    1      |       647210 | +0.2122      | Omits PennyLane VQC circuit while keeping classical embedding        |
| No Fusion             |     0.974  |     0.7714 |    1      |       651650 | +0.2122      | Direct concatenation replacing gated residual hybrid fusion          |
| No Attention          |     0.974  |     0.7714 |    1      |       647234 | +0.2122      | Bypasses spatial/feature threat attention refinement module          |
| No Transformer        |     0.974  |     0.7714 |    0.9996 |       117570 | +0.2122      | Direct VQC path bypassing MultiHeadAttention layers                  |
| Cross Entropy         |     0.974  |     0.7714 |    1      |       647234 | +0.2122      | Standard cross-entropy loss replacing cost-sensitive Focal Loss      |
| No Optimization       |     0.98   |     0.8523 |    1      |       647234 | +0.2931      | Un-trained random initialization evaluated prior to gradient descent |