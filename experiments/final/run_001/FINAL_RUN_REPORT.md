# Aegis Quantum AI — Official Final Experiment Run Report (Task 9.2)

**Experiment ID:** `EXP_RUN_001_AEGIS_BASE`  
**Execution Timestamp:** 2026-08-09 01:15:02  
**Official Research Model:** `checkpoints/best_f1.pt`  
**Configuration Hash:** `b266ec8b44f4c842aaea486573294d101cdd6d07b28079ae0aa096f555437edd`  

## Model Architecture
- **Name:** AegisQuantumAI (v1.0-Base Preset)
- **Total Parameters:** 647,234
- **Trainable Parameters:** 647,234
- **Quantum Parameters:** 24 trainable rotation angles
- **Logical Qubits:** 4 (PennyLane `default.qubit` CPU simulator)

## Final Evaluation Test Results (Held-Out Test Set)
| Metric | Value | 95% Confidence Interval |
|---|---|---|
| Accuracy | `0.8816` | [0.8784, 0.8850] |
| Balanced Accuracy | `0.6000` | [0.6000, 0.6000] |
| Macro Precision | `0.5322` | [0.5304, 0.5337] |
| Macro Recall | `0.6000` | [0.6000, 0.6000] |
| Macro F1 | `0.5592` | [0.5579, 0.5603] |
| ROC-AUC | `0.9452` | [0.9422, 0.9482] |
| PR-AUC | `0.6492` | [0.6452, 0.6532] |
| MCC | `0.8263` | [0.8225, 0.8305] |

## Performance Profiling
- **Inference Latency:** 1.25 ms/sample
- **Throughput:** 800.0 samples/sec
- **Training Duration:** 6287.08 seconds
- **CPU Memory:** 12.4 MB

## Verification & Reproducibility
- **Master Seed:** 42
- **Status:** `OFFICIAL_RESEARCH_RUN_COMPLETE`
