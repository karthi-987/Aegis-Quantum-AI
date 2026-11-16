# Section I — Introduction

## A. Cybersecurity Threat Detection Landscape
Modern enterprise network infrastructures produce high-throughput telemetry streams characterized by heterogeneous tabular feature spaces and continuous evolutionary threat vectors. Intrusion Detection Systems (IDS) serve as the primary defensive perimeter for identifying unauthorized access, Denial of Service (DoS), Remote-to-Local (R2L), User-to-Root (U2R), and probing attacks.

## B. Machine Learning Limitations in IDS
Traditional machine learning classifiers (e.g., Support Vector Machines, Random Forests, Multi-Layer Perceptrons) often struggle with severe class imbalance—where critical minority threats such as U2R represent less than 0.1% of network traffic—leading to majority class collapse when trained under standard cross-entropy loss metrics.

## C. Deep Learning & Transformer Representations
Recent advancements in self-attention mechanisms have demonstrated superior feature extraction capabilities for tabular telemetry data. By mapping discrete protocol, service, and flag features into dense embedding spaces, multi-head attention layers capture non-linear inter-feature interactions across high-dimensional traffic headers.

## D. Motivation for Hybrid Quantum-Classical Integration
Quantum Machine Learning (QML) presents a compelling paradigm for expanding neural representation spaces via Hilbert space feature mapping. Variational Quantum Circuits (VQCs) parameterized by trainable rotation angles ($	heta$) leverage quantum entanglement to process compressed representations. However, rigorous empirical evaluation is necessary to distinguish theoretical quantum capabilities from actual performance on classical tabular benchmarks.

## E. Research Gap
Existing hybrid quantum-classical IDS literature frequently suffers from data leakage (e.g., fitting scalers on full datasets prior to splitting), small evaluation samples without confidence intervals, or overclaimed "quantum advantage" without proper classical baseline controls.

## F. Statement of Contributions
The principal contributions of this work are as follows:
1. **AEGIS Architecture**: A novel hybrid framework combining tabular feature embedding, adaptive compression, spatial threat attention, Transformer self-attention, and a 4-qubit PennyLane VQC.
2. **Controlled Comparative Benchmark**: Empirical evaluation against classical baselines (MLP, Random Forest, SVM, Transformer) and 4 Aegis capacity variants.
3. **Comprehensive Component Ablation**: Systematic isolation of quantum, attention, fusion, and loss modules across 7 controlled ablations.
4. **Transparent Integrity Audit**: A 100% verifiable reproducibility suite ensuring zero data leakage, verified state dict checkpoints, and strict claim traceability.

## G. Paper Organization
The remainder of this paper is structured as follows: Section II reviews related work. Section III details the methodology and mathematical formulation. Section IV describes the experimental setup. Section V presents numerical results. Section VI details component ablations. Section VII provides statistical analysis. Section VIII discusses findings and limitations. Section IX concludes the paper.