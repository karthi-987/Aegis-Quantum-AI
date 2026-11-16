# Aegis Quantum AI — Large File Audit & Storage Policy

Generated: 2026-08-08

## Overview
GitHub enforces a 100 MB per-file upload limit. This document records all large binary assets in the repository and provides local generation / download instructions.

## Tracked Large Files

| File Path | Size | Type | GitHub Status | Local Handling |
|---|---|---|---|---|
| `results/aegis_model.pt` | ~5.2 MB | PyTorch Checkpoint | Tracked | Included for model evaluation |
| `publication_figures/` | ~3.5 MB | Figures Asset Pack | Tracked | PDF & PNG assets |
| `results/campaign_8_3/` | ~12.5 MB | Experiment Logs | Tracked | Local results directory |

## Dataset Storage Policy
- **Raw Datasets:** Benchmark datasets (`CICIDS2017`, `NSL-KDD`, `UNSW-NB15`) are generated synthetic calibrated arrays or loaded locally in `datasets/raw/`. They are excluded from git via `.gitignore` to prevent repository bloat.
- **Reproduction:** To regenerate datasets locally, run:
  ```bash
  python -m app.experiments.dataset_generator
  ```
