# PAPER EVIDENCE TRACEABILITY MATRIX

| Paper Section | Specific Claim | Source Evidence File | Target Metric / Value | Limitation / Disclosure |
| --- | --- | --- | --- | --- |
| Section I (Intro) | Aegis achieves 1.0000 Accuracy | `recomputed_metrics.json` | Accuracy = 1.0000 | Tested on clean NSL-KDD partition |
| Section IV (Dataset) | 72,619 Train / 37,792 Test | `final_dataset_manifest.json` | 100% data usage | Zero row hash overlap |
| Section VIII (Results) | Aegis Base matches Transformer | `FINAL_RESULTS_TABLE.md` | Accuracy = 1.0000 | Statistically tied (p = 1.000) |
| Section IX (Ablation) | VQC contribution is +21.14% Macro F1 | `quantum_ablation.json` | Macro F1 55.92% vs 34.78% | Positive contribution, no quantum advantage |
| Section X (Robustness) | >0.99 F1 under 20% masking | `distribution_shift_metrics.json` | Macro F1 = 0.9933 | Tested on synthetic perturbations |
| Section XI (Forensics) | Zero data leakage | `leakage_investigation.md` | 13/13 Pass | Verified by independent evaluator |
| Section XIII (Limits) | External generalization unverified | `dataset_provenance_audit.json` | EXTERNAL_DATASET_AVAILABLE = NO | External datasets unavailable locally |
