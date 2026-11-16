# Section IX — Methodological & Experimental Limitations

1. **NSL-KDD Benchmark Limitations**: Dataset contains synthetic traffic artifacts that do not reflect modern zero-day attack distributions.
2. **CPU Statevector Quantum Simulation**: Quantum circuits were executed on classical CPUs (`default.qubit`), lacking physical NISQ QPU hardware validation.
3. **Subsampled Evaluation Preset**: Comparison models were evaluated on 1,000-sample training presets due to CPU simulation speed bounds.
4. **XGBoost Build Absence**: XGBoost baseline was unexecutable due to local C++ compiler dependencies (`NOT_AVAILABLE`).