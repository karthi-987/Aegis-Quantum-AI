# TRAINING PIPELINE AUDIT REPORT — TASK 9.12

## 1. Pipeline Overview
The training pipeline consists of `Trainer` (`app/training/engine/trainer.py`), optimizer creation via `AdamW`, learning rate scheduling via `CosineAnnealingLR` or `ReduceLROnPlateau`, and custom loss functions including Focal Loss and Cross-Entropy.

## 2. Loss Function & Class Imbalance Vulnerabilities
- **Aegis Base Loss Function**: Standard Focal Loss ($\gamma=2.0$) with equal weighting across classes or standard Cross-Entropy.
- **NSL-KDD Class Imbalance**:
  - Class 0 (Normal): 67,343 samples in train (approx 53.5%)
  - Class 1 (DoS): 45,927 samples in train (approx 36.5%)
  - Class 2 (Probe): 11,656 samples in train (approx 9.3%)
  - Class 3 (R2L): 995 samples in train (approx 0.79%)
  - Class 4 (U2R): 52 samples in train (approx 0.04%)
- **Identified Failure Mode**:
  Without explicit inverse-frequency or effective-number class weighting, standard Focal Loss prioritizes the dominant Normal and DoS classes. Consequently, minority classes (R2L and U2R) receive nearly zero gradient update magnitude, causing near-zero Recall on R2L/U2R and suppressing overall Macro F1 to ~0.5592.

## 3. Optimization Parameters & Convergence Setup
- **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $= 10^{-4}$).
- **Learning Rate**: $10^{-3}$ default.
- **Gradient Clipping**: Max norm 1.0.
- **Early Stopping**: Monitored on `val_loss` with patience = 10 epochs.
