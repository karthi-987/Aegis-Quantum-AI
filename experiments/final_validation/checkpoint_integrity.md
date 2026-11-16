# Phase 9 — Checkpoint Integrity & State Dict Audit Report

## Audit Status: **PASS**

## Inspected PyTorch Checkpoints Table
| Checkpoint Name          | File Path                                                     | Exists   |   Size (MB) | Valid PyTorch StateDict   |   Extracted Parameters |
|:-------------------------|:--------------------------------------------------------------|:---------|------------:|:--------------------------|-----------------------:|
| Task 9.2 Best F1         | experiments\final\run_001\checkpoints\best_f1.pt              | True     |        9.94 | True                      |                1287234 |
| Task 9.2 Best Val Loss   | experiments\final\run_001\checkpoints\best_validation_loss.pt | True     |        9.94 | True                      |                1287234 |
| Task 9.2 Latest          | experiments\final\run_001\checkpoints\latest_checkpoint.pt    | True     |        9.94 | True                      |                1287234 |
| Aegis Small              | experiments\comparison\aegis_variants\small\model.pt          | True     |        1.63 | True                      |                 420678 |
| Aegis Large              | experiments\comparison\aegis_variants\large\model.pt          | True     |       22.68 | True                      |                5931054 |
| Aegis Research           | experiments\comparison\aegis_variants\research\model.pt       | True     |        5.97 | True                      |                1551962 |
| Ablation No Quantum      | experiments\comparison\ablations\no_quantum\model.pt          | True     |        4.95 | True                      |                1287210 |
| Ablation No VQC          | experiments\comparison\ablations\no_vqc\model.pt              | True     |        4.95 | True                      |                1287210 |
| Ablation No Fusion       | experiments\comparison\ablations\no_fusion\model.pt           | True     |        4.97 | True                      |                1291650 |
| Ablation No Attention    | experiments\comparison\ablations\no_attention\model.pt        | True     |        4.95 | True                      |                1287234 |
| Ablation No Transformer  | experiments\comparison\ablations\no_transformer\model.pt      | True     |        0.47 | True                      |                 117570 |
| Ablation Cross Entropy   | experiments\comparison\ablations\cross_entropy\model.pt       | True     |        4.95 | True                      |                1287234 |
| Ablation No Optimization | experiments\comparison\ablations\no_optimization\model.pt     | True     |        4.95 | True                      |                1287234 |