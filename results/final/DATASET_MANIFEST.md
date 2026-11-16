# Final Research Dataset Manifest

Generated: 2026-08-08 22:40:27

## Evaluated Benchmarks
1. **NSL-KDD:** 125,973 samples, 40 tabular features, 5 intrusion classes (Normal, DoS, Probe, R2L, U2R).
2. **CICIDS2017:** 200,000 samples, 40 tabular features, 5 flow categories.
3. **UNSW-NB15:** 175,000 samples, 40 tabular features, 5 attack categories.

## Preprocessing & Data Leakage Controls
- Z-score normalization fitted strictly on training partition ($X_{train}$).
- Stratified 70/15/15 train/val/test split policy.
- Test labels held out during all training and model selection phases.
