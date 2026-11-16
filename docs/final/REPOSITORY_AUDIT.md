# Aegis Quantum AI — Repository Audit Report

Generated: 2026-08-08

## Audit Overview
A complete audit of the codebase was conducted to classify all repository assets into `KEEP`, `ARCHIVE`, `REMOVE`, and `REVIEW`.

## Asset Classification

### KEEP (Core Source Code & Deliverables)
- `app/` — All core Python modules (ai, training, evaluation, benchmark, experiments, publication)
- `tests/` — Test suite (38 test files, 1,223 tests passing)
- `docs/paper/` — IEEE paper LaTeX, Docx, references.bib, and section drafts
- `docs/thesis/` — Complete M.E. thesis chapters and appendices
- `docs/final/` — Final submission deliverables
- `results/` — Experimental campaign results, final_results.json, final_results.csv, experiment_manifest.json
- `results/publication/` — 16 IEEE figures (PNG, PDF, SVG) and 10 tables (CSV, MD, LaTeX, HTML)
- `results/reproducibility/` — Reproducibility packages & guide
- `scripts/` — Health check, setup, CLI, demo, and reproduction runners
- `README.md`, `LICENSE`, `NOTICE`, `CITATION.cff`, `FINAL_RESEARCH_CHECKLIST.md`

### ARCHIVE (Historical Development Artefacts)
- `publication_figures/` — Original raw assets index

### REMOVE (Transient & Local Environment Artefacts)
- `__pycache__/`
- `.pytest_cache/`
- `build/`
- `.env` (Use `.env.example`)

### REVIEW
- `tmp_check.py` — Debug scratch file (to be cleaned prior to public release)
