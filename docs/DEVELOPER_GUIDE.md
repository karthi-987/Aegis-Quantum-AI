# Aegis Quantum AI — Developer Guide

## Architecture Overview
The framework consists of 15 core packages located under `app/`:
- `ai/`: Neural network models, VQC quantum layers, adaptive compression.
- `core/`: Data ingestion, pipeline, logging, middleware.
- `training/`: Training engine, loss functions, optimizers.
- `explainability/`: XAI, SHAP, and LIME explanation engines.
- `dashboard/`: PySide6 GUI desktop interface.
- `workflow/`: Automation orchestrator.
- `plugins/`: Dynamic offline plugin framework.
- `release/`: Release engineering, auditing, and packaging.

## Running Tests
Execute pytest across the test suite:
```bash
python -m pytest tests/
```
