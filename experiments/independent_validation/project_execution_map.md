# PROJECT EXECUTION MAP — TASK 9.10

```text
Raw NSL-KDD Dataset (KDDTrain+.txt / KDDTest+.txt)
    ↓
CybersecurityDatasetLoader (load('NSL-KDD'))
    ↓
Train / Test Split (72,619 Train / 37,792 Test)
    ↓
Validation Split (15,562 Val from Train)
    ↓
StandardScaler.fit(X_train) [Isolated]
    ↓
Feature Transformation (X_train, X_val, X_test)
    ↓
Model Evaluation / Inference (Transformer, Aegis Base, Aegis Large)
    ↓
Saved Checkpoints / Prediction Logits
    ↓
Label Decoding (0=Normal, 1=DoS, 2=Probe, 3=R2L, 4=U2R)
    ↓
Independent Metric Calculation (sklearn)
```
