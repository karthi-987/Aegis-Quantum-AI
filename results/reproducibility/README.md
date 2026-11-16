# Aegis Quantum AI — Local Reproducibility Package

This package contains complete instructions and provenance manifests to reproduce all experimental campaign results locally without external cloud dependencies.

## Quick Start
```bash
# Run complete experimental campaign
python -m app.experiments.task_8_3_runner

# Analyze results and generate figures/tables
python -m app.publication.results_analyzer

# Run test suite
python -m pytest tests/ -q --tb=short
```
