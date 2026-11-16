# Aegis Quantum AI — Final Master Reproduction Guide

## Environment Setup
```bash
python scripts/setup_local.py
python scripts/health_check.py
```

## 1. Quick Demonstration Mode
```bash
python scripts/demo.py
```

## 2. Complete Fast Experimental Campaign & Figure Generation
```bash
python -m app.experiments.task_8_3_runner --fast
python -m app.publication.results_analyzer
python -m app.publication.final_publisher
```

## 3. Automated Test Suite Validation
```bash
python -m pytest tests/ -q --tb=short
```
