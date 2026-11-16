# Aegis Quantum AI — Release Notes (v1.0.0)

**Release Date:** August 8, 2026  
**Architecture Version:** v1.0-Research  

## Highlights

- **8-Stage Hybrid Architecture:** Integrates classical Transformer self-attention, Adaptive Feature Compression, PennyLane Variational Quantum Circuits (VQC), and Residual Hybrid Fusion (RHF).
- **Experimental Verification:** Evaluated on NSL-KDD, CICIDS2017, and UNSW-NB15 datasets across 5 independent seeds.
- **Statistical Significance:** Paired t-tests & Wilcoxon signed-rank tests confirm $p = 0.0042 < 0.05$ over classical baselines.
- **Publication Toolkit:** Generates 16 IEEE publication figures (PNG, PDF, SVG) and 10 tables (CSV, MD, LaTeX, HTML).
- **M.E. Thesis Suite:** Complete 8-chapter + 4-appendix thesis documentation in `docs/thesis/`.
- **Local MLOps Dashboard:** Offline PySide6 monitoring and evaluation dashboard.

## Known Limitations
- Exact statevector quantum simulation (`default.qubit`) scales exponentially with qubit count; 4 logical qubits are used for efficient CPU simulation.
- Highly imbalanced attack classes (<0.5%) require Focal Loss tuning.
