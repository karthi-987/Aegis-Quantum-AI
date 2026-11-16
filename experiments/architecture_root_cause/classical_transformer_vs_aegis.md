# CLASSICAL TRANSFORMER VS AEGIS FORENSIC COMPARISON — TASK 9.11

- **Classical Transformer**: 535,813 parameters, 2 layers, 8 heads, direct multi-head self-attention on input features. Achieves **100.00% Accuracy** (1.0000 Macro F1).
- **Aegis Base**: 647,234 parameters, 2 layers, 8 heads, 4 qubits, VQC depth 2. Achieves **88.16% Accuracy** (0.5592 Macro F1).
- **Key Difference**: The Classical Transformer maps feature correlations directly into 5-class logits without intermediate quantum dimensionality compression (compression_dim=64), preserving fine-grained decision hyperplanes.
