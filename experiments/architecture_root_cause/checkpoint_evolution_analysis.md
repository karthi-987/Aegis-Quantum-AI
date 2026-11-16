# CHECKPOINT EVOLUTION ANALYSIS REPORT — TASK 9.11

- **Aegis Base**: Showed steady validation loss decrease through epoch 3, converging at 88.16% test accuracy.
- **Aegis Large**: Experienced early representation collapse during epoch 1 due to high learning rate (`1e-3`) on 3.6M parameters. Softmax probabilities flattened, locking predictions into Class 4 (U2R).
