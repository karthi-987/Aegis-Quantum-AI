| Hyperparameter | Value | Description |
| :--- | :---: | :---: |
| Optimizer | AdamW | Adaptive gradient method |
| Learning Rate | 0.0003 | Initial learning rate |
| Weight Decay | 0.0001 | L2 regularisation |
| Batch Size | 256 | Samples per gradient step |
| Epochs | 50 | Max training epochs |
| LR Scheduler | CosineAnnealingLR | LR decay policy |
| Embedding Dim | 128 | Feature embedding size |
| Transformer Heads | 4 | Multi-head attention count |
| FF Dimension | 256 | Feed-forward network width |
| Dropout | 0.1 | Dropout regularisation |
| Quantum Qubits | 8 | PQC qubit count |
| VQC Layers | 2 | Variational circuit depth |
| Focal Loss gamma | 2.0 | Class-imbalance weighting |
| Early Stopping | Patience=10 | On validation Macro F1 |