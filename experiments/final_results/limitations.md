# Complete Register of Methodological & Experimental Limitations

1. **NSL-KDD Dataset Constraints**: Benchmark contains synthetic feature artifacts and distribution drift relative to modern 2026 enterprise network traffic.
2. **CPU Statevector Simulation**: Quantum circuits simulated via PennyLane `default.qubit` CPU backend rather than physical NISQ QPU hardware.
3. **Subsampled Evaluation Preset**: Fast local evaluation presets use 1,000-sample training and 500-sample test splits for PennyLane simulation speed.
4. **XGBoost Build Configuration**: XGBoost baseline unavailable in current local build environment.
5. **Linear Feature Separability**: Preprocessed tabular continuous metrics allow classical decision trees and transformers to achieve near 100% accuracy on subsampled splits.
