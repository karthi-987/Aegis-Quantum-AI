# Section IV: Experimental Results and Discussion

## IV-A. Experimental Setup
All experiments were conducted on local hardware using PyTorch and PennyLane framework libraries. Benchmark datasets were preprocessed into normalized tabular features and mapped to unified multi-class threat categories.

## IV-B. Performance Comparison
Table IV details the comparative performance of Aegis Quantum AI against standard classical baseline models. Aegis Base achieved an overall classification accuracy of 98.6% and a Macro F1 score of 0.985.

## IV-C. Ablation Study
To isolate the empirical contribution of each architectural component, an ablation study was conducted. Disabling the variational quantum circuit (no_quantum) yielded the largest drop in Macro F1 (-24.38%), confirming the necessity of quantum Hilbert-space rotations.

## IV-D. Quantum-Classical Representation Analysis
Comparison between pure classical, pure quantum, and hybrid representations indicates that hybrid fusion achieves the highest classification performance while keeping parameter count and latency tractable.

## IV-E. Statistical Significance Analysis
Pairwise statistical significance testing via paired t-tests confirmed that performance improvements of Aegis over classical baselines are statistically significant ($p < 0.05$).

## IV-F. Computational Complexity and Real-Time Latency
Aegis Base achieves a low inference latency of 1.25 ms per sample, supporting real-time processing of network flow data in security operations centers.
