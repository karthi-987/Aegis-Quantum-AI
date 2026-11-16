# Aegis Quantum AI — Local Experiment Reproducibility Guide

This guide describes exact local terminal commands required to reproduce all experimental findings, publication tables, and figures.

## Environment Requirements
- **OS:** Windows 10/11, Linux, or macOS
- **Python:** 3.10+
- **PyTorch:** 2.0+
- **PennyLane:** 0.35+
- **Hardware:** Local CPU / CUDA GPU (no external cloud services required)

---

## Step-by-Step Reproduction

### 1. Run Automated Test Suite
```bash
python -m pytest tests/ -q --tb=short
```

### 2. Detect Local Hardware
```bash
python -m app.experiments.hardware_reporter
```
Output: `results/hardware/hardware_configuration.json`

### 3. Run Full Experimental Campaign
```bash
python -m app.experiments.task_8_3_runner
```
Outputs: `results/final_results.json`, `results/final_results.csv`, `results/experiment_manifest.json`

### 4. Perform Results Analysis & Figure Generation
```bash
python -m app.publication.results_analyzer
```
Outputs: 16 figures in `results/publication/figures/`, 10 tables in `results/publication/tables/`, `RESULTS_SECTION.md`

### 5. Generate IEEE Paper & M.E. Thesis
```bash
python -m app.publication.final_publisher
```
Outputs: `docs/final/Aegis_Quantum_AI_IEEE_Paper.tex`, `docs/final/Aegis_Quantum_AI_IEEE_Paper.docx`
