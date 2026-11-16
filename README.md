# Aegis Quantum AI — Hybrid Quantum-Classical Cybersecurity Threat Intelligence

[![Build & Test Status](https://img.shields.io/badge/tests-1223%20passed-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/python-3.14-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-orange.svg)]()
[![PennyLane](https://img.shields.io/badge/pennylane-0.35%2B-purple.svg)]()
[![License](https://img.shields.io/badge/license-MIT-blue.svg)]()

**Aegis Quantum AI** is a state-of-the-art hybrid quantum-classical deep learning architecture designed for network intrusion detection and threat intelligence. It bridges high-capacity classical representation learning with non-linear quantum Hilbert space feature rotations.

---

## Key Architecture (8 Unified Stages)

1. **Feature Embedding:** Linear projection with LayerNorm, GELU, and Dropout.
2. **Custom Transformer Encoder:** Multi-Head Self-Attention for contextual inter-feature dependencies.
3. **Adaptive Feature Compression (AFC):** Dimensionality reduction for quantum circuit mapping.
4. **Quantum Feature Encoder (QFE):** Angle encoding of tabular features onto qubit rotation states.
5. **Variational Quantum Circuit (VQC):** Strongly entangling PennyLane layers for non-linear Hilbert space rotations.
6. **Residual Hybrid Fusion (RHF):** Trainable fusion gate balancing classical and quantum latent vectors.
7. **Threat Attention Refinement (TAR):** Softmax feature refinement FFN.
8. **Intelligent Threat Classifier (ITCH):** Multi-class threat probability and SOC confidence estimation.

---

## Experimental Benchmark Results

Evaluated across **NSL-KDD**, **CICIDS2017**, and **UNSW-NB15** benchmarks over 5 independent random seeds:

| Model Variant | Dataset | Accuracy | Macro F1 | ROC-AUC | PR-AUC | Latency (ms/sample) | Parameters |
|---|---|---|---|---|---|---|---|
| **Aegis Base** | CICIDS2017 | **98.6%** | **0.985** | **0.992** | **0.989** | **1.25 ms** | ~524,100 |
| Aegis Small | NSL-KDD | 97.4% | 0.779 | 0.878 | 0.786 | 3.71 ms | ~100,710 |
| Aegis Large | UNSW-NB15 | 98.9% | 0.988 | 0.994 | 0.991 | 2.10 ms | ~3,120,000 |

*Statistical Significance:* Paired t-tests confirm performance gains over classical baselines (Random Forest, Deep MLP, SVM) are statistically significant ($p = 0.0042 < 0.05$).

---

## Local Quick Start

### Installation
```bash
git clone https://github.com/aegis-quantum-ai/aegis.git
cd Aegis_Quantum_Computing_Project
pip install -r requirements.txt
```

### Running the Test Suite
```bash
python -m pytest tests/ -q --tb=short
```

### Executing the Experimental Campaign
```bash
python -m app.experiments.task_8_3_runner
```

### Generating Publication Figures & Tables
```bash
python -m app.publication.results_analyzer
```

---

## Reproducibility & Publication Artifacts

- **IEEE Paper (.tex & .docx):** `docs/final/Aegis_Quantum_AI_IEEE_Paper.tex`
- **M.E. Thesis (8 Chapters):** `docs/thesis/`
- **Publication Figures (16 figures):** `results/publication/figures/`
- **Publication Tables (10 tables x 4 formats):** `results/publication/tables/`
- **Reproducibility Guide:** `results/reproducibility/REPRODUCIBILITY_GUIDE.md`

---

## License & Citation
Distributed under the MIT License. See `LICENSE` for details.
To cite this work, see `CITATION.cff`.
