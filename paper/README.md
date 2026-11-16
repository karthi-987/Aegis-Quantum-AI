# Aegis Quantum AI — IEEE Paper Publication Package

This directory contains the final evidence-backed IEEE research paper manuscript, figures, tables, reference audit packages, and submission manifests for:

**"Aegis Quantum AI: A Hybrid Quantum-Classical Deep Learning Framework for Cyber Attack Detection"**

---

## Directory Inventory

- `AEGIS_QUANTUM_AI_IEEE_PAPER.md`: Complete IEEE-formatted Markdown manuscript.
- `AEGIS_QUANTUM_AI_IEEE_PAPER.tex`: Official IEEEtran LaTeX document (`\documentclass[conference]{IEEEtran}`).
- `figures/`: Publication-quality PNG figures copied from verified Task 9.13 and 9.15 experiments.
- `tables/`: Markdown and LaTeX results tables copied from Task 9.16.
- `references/REFERENCES_TO_VERIFY.md`: Literature verification package mapping citation placeholders `[REF-01]` through `[REF-10]`.
- `CLAIM_AUDIT.md`: Quality control audit verifying zero overclaiming.
- `PAPER_EVIDENCE_TRACEABILITY.md`: Traceability matrix mapping paper sections to frozen evidence files.

---

## Verification & Compilation Commands

1. **Verify Paper Assets & Claims**:
   ```bash
   python scripts/verify_task_9_17_paper.py
   ```
2. **Run Task Unit Tests**:
   ```bash
   python -m pytest tests/test_task_9_17_paper.py -v
   ```
3. **Run Complete Repository Test Suite**:
   ```bash
   python -m pytest tests/ -q --tb=short
   ```
