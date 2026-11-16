# BASE VS LARGE CONFIGURATION DIFF — TASK 9.11

| Parameter | Aegis Base | Aegis Large | Change Status |
|---|---|---|---|
| `embedding_dim` | 128 | 256 | **CHANGED** (2.0x) |
| `transformer_layers` | 2 | 3 | **CHANGED** (+1 layer) |
| `transformer_heads` | 8 | 8 | **SAME** |
| `compression_dim` | 64 | 128 | **CHANGED** (2.0x) |
| `num_qubits` | 4 | 4 | **SAME** |
| `quantum_layers` | 2 | 3 | **CHANGED** (+1 layer) |
| `fusion_dim` | 64 | 128 | **CHANGED** (2.0x) |
| `attention_heads` | 4 | 8 | **CHANGED** (2.0x) |
| `classifier_hidden_dim` | 128 | 256 | **CHANGED** (2.0x) |
| `dropout` | 0.1 | 0.1 | **SAME** |
| `learning_rate` | 0.001 | 0.001 | **SAME** (Unscaled for 5.5x larger model) |
| `weight_decay` | 0.0001 | 0.0001 | **SAME** |
| `optimizer` | AdamW | AdamW | **SAME** |
| `total_parameters` | 647,234 | 3,597,358 | **CHANGED** (**5.56x Scaling**) |
