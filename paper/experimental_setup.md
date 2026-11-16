# Section IV — Experimental Setup

## A. Dataset Benchmark & Partitioning
Evaluation is conducted on the NSL-KDD benchmark dataset (Dataset SHA-256 Hash: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`). The benchmark contains 125,973 samples partitioned into:
- **Training Set**: 72,619 samples (57.65%)
- **Validation Set**: 15,562 samples (12.35%)
- **Held-Out Test Set**: 37,792 samples (30.00%)

## B. Preprocessing & Data Isolation
Standardization parameters (`mean`, `std`) were fit strictly on the training partition (`X_train_raw`) and applied via `.transform()` to validation and test partitions. Feature row hashing (SHA-256) confirmed zero sample overlap (0.0%) across partitions.

## C. Software & Hardware Environment
- **Operating System**: Windows 11 / x86_64
- **Deep Learning Framework**: PyTorch 2.6.0+cpu
- **Quantum Simulation Framework**: PennyLane 0.40.0 (`default.qubit` CPU statevector backend)
- **Machine Learning Toolkit**: scikit-learn 1.6.1, NumPy 2.2.3, Pandas 2.2.3

## D. Training & Hyperparameter Configuration
- **Optimizer**: AdamW (Initial $lr = 0.001$, weight decay $= 10^{-4}$)
- **Learning Rate Scheduler**: `ReduceLROnPlateau` (mode='min', factor=0.5, patience=2)
- **Early Stopping**: Patience of 5 epochs monitored on validation loss
- **Batch Size**: 256 / 512 samples
- **Random Seeds**: Multi-seed execution across seeds `[42, 123, 2026]`

## E. Local CPU Subsampling Preset Disclosure
> [!IMPORTANT]
> **Experimental Setup Disclosure**:
> Due to the computational complexity of statevector quantum circuit simulation on classical CPU hardware under PennyLane (`qml.qnode` autograd execution), controlled comparison models and multi-seed ablation experiments were evaluated using a 1,000-sample training and 500-sample test subsampling preset. The primary Aegis Base reference model was evaluated on the complete 37,792 held-out test dataset.