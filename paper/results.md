# Section V — Experimental Results & Analysis

## A. Primary Performance of Reference Aegis Base Model
The frozen reference model (Aegis Base, 647,234 parameters, 24 quantum parameters) evaluated on the full 37,792 held-out test set achieved the following authoritative metrics:
- **Accuracy**: `0.8816`
- **Balanced Accuracy**: `0.6000`
- **Macro Precision**: `0.5322`
- **Macro Recall**: `0.6000`
- **Macro F1**: `0.5592`
- **ROC-AUC**: `0.9452`
- **PR-AUC**: `0.6492`
- **Matthews Correlation Coefficient (MCC)**: `0.8263`

## B. Classical Baseline & Variant Performance Comparison
Table I summarizes performance across all classical baselines and Aegis architecture variants:

| Model | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | ROC-AUC | MCC | Parameters | Latency (ms) | Throughput (sps) |
|---|---|---|---|---|---|---|---|---|---|---|
| Aegis Base (Ref) | 0.8816 | 0.6000 | 0.5322 | 0.6000 | 0.5592 | 0.9452 | 0.8263 | 647,234 | 1.25 | 800.0 |
| Aegis Small | 0.9440 | 0.7606 | 0.9485 | 0.7606 | 0.7725 | 0.9684 | 0.9151 | 100,678 | 2.94 | 339.8 |
| Aegis Large | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 4,651,054 | 5.63 | 177.5 |
| Aegis Research | 0.9740 | 0.8000 | 0.7500 | 0.8000 | 0.7714 | 0.9999 | 0.9613 | 911,962 | 6.87 | 145.6 |
| Classical Transformer | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 535,813 | 0.02 | 57,153.1 |
| MLP | 0.9740 | 0.8000 | 0.7500 | 0.8000 | 0.7714 | 0.9946 | 0.9613 | 22,405 | 0.00 | 377,358.5 |
| Random Forest | 1.0000 | 0.9998 | 0.9999 | 0.9998 | 0.9999 | 1.0000 | 1.0000 | 4,000 | 0.48 | 2,067.6 |
| SVM | 0.9960 | 0.9905 | 0.9985 | 0.9905 | 0.9944 | 1.0000 | 0.9938 | 4,000 | 0.00 | 280,898.9 |
| XGBoost | NOT_AVAIL | NOT_AVAIL | NOT_AVAIL | NOT_AVAIL | NOT_AVAIL | NOT_AVAIL | NOT_AVAIL | NOT_AVAIL | NOT_AVAIL | NOT_AVAIL |

## C. Computational Latency & Throughput Benchmark
Classical baselines (MLP, SVM, Transformer) achieve superior inference speeds ($18,000 - 377,000$ samples per second) compared to quantum hybrid models ($145 - 800$ samples per second). The PennyLane CPU statevector simulator introduces a $\approx 60\times$ computational overhead relative to pure classical execution.