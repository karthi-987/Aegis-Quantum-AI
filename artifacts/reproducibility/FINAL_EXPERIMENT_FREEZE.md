# Aegis Quantum AI — Final Experiment Freeze Report (Task 9.1)

**Freeze Date:** 2026-08-08 23:13:24  
**Configuration Hash:** `b630712f49ee027cca15a92b8cad0751c52bb3d902f00ab229395f262382ce4e`  
**Architecture Version:** 1.0.0 (v1.0-Research)  
**Execution Mode:** Local Only (CPU PennyLane Statevector Simulation)  

---

## Experiment Summary & Freeze Status

| Parameter | Status | Value / Setting |
|---|---|---|
| Experiment Name | `FROZEN` | `aegis_quantum_ai_final` |
| Primary Dataset | `FROZEN` | NSL-KDD (LOCAL_RAW_DATASET_FOUND) |
| Total Samples | `FROZEN` | 125,973 samples |
| Input Dimension | `FROZEN` | 40 tabular features |
| Classification Taxonomy | `FROZEN` | 5 Unified Intrusion Classes |
| Train / Val / Test Split | `FROZEN` | 70% Train / 15% Val / 15% Test (Seed: 42) |
| Model Architecture | `FROZEN` | `AegisQuantumAI` (v1.0-Base Preset, 647,234 Parameters) |
| Logical Qubits | `FROZEN` | 4 Qubits (Arctan Angle Encoding) |
| VQC Depth | `FROZEN` | 2 Strongly Entangling Quantum Layers (24 QML Parameters) |
| Optimizer | `FROZEN` | AdamW ($	ext{lr} = 0.001$, $	ext{weight\_decay} = 10^{-4}$) |
| Loss Function | `FROZEN` | Cross Entropy Loss / Focal Loss ($\gamma = 2.0$) |
| Training Epochs | `FROZEN` | 50 Epochs (Batch Size: 32, Patience: 10) |
| Primary Metrics | `FROZEN` | Accuracy, Macro F1, ROC-AUC, PR-AUC |
| Master Seed | `FROZEN` | 42 |

---

## Final 5-Class Label Mapping

1. **Class 0:** Normal / Benign Traffic
2. **Class 1:** DoS / DDoS (Denial of Service)
3. **Class 2:** Probe / Reconnaissance / PortScan
4. **Class 3:** R2L / Brute-Force / Exploitation
5. **Class 4:** U2R / WebAttack / Injection

---

## Local Hardware & Environment
- **OS Platform:** Windows (11)
- **CPU:** Intel/AMD Multi-Core (24 cores)
- **RAM:** 16.0 GB
- **PyTorch / PennyLane:** 2.13.0+cpu / PennyLane 0.35+
- **Git Commit:** `UNKNOWN` (Branch: `master`)

---

## Reproducibility Verification
Run `python scripts/validate_final_experiment.py` or `pytest tests/test_final_experiment_freeze.py` to verify configuration integrity.
