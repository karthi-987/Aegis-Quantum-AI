# ADD-ONLY IMPLEMENTATION PLAN
## CIC-IDS-2017 Comparative Evaluation — Aegis Quantum AI Project

**Generated:** 2026-11-16T07:35:00Z  
**Auditor:** Automated Protection Audit  
**Branch:** `research/cic-ids2017-comparison`  
**Constraint:** NO modifications to existing files except explicitly listed minimal additive edits.

---

## 1. Audit Summary

### 1.1 Repository State
| Property | Value |
|---|---|
| Total files | 48,467 |
| Python source files | 590 |
| Git branch | `master` |
| Git status | **DIRTY — no commits yet** (all files are staged, modified, or untracked) |
| Commit count | 0 (empty history) |

> **CRITICAL RISK**: The repository has zero commits. There is no git history to roll back to. The first action on the new branch should be to make an initial commit to establish a recovery point.

### 1.2 Directory Structure (by file count)
| Directory | Files |
|---|---|
| `experiments/` | 31,978 |
| `results/` | 14,992 |
| `app/` | 887 |
| `tests/` | 133 |
| `docs/` | 178 |
| `scripts/` | 73 |
| `paper/` | 127 |
| `datasets/` | 32 |
| `artifacts/` | 4 |

### 1.3 Python Entry Points
| File | Purpose |
|---|---|
| `main.py` | Root launcher (small, delegates to app/) |
| `app/main.py` | FastAPI application entry point |
| `run_pipeline.py` | Research pipeline runner |
| `test_e2e.py` | End-to-end test (root level) |
| `test_preprocessing_e2e.py` | Preprocessing E2E test |
| `tmp_check.py` | Scratch/debug script |

### 1.4 Protected Checkpoints (SHA-256 Verified)
| File | Size | SHA-256 |
|---|---|---|
| `results/aegis_model.pt` | 5.0 MB | `4CF7F7B083D97...EB0677` |
| `experiments/task_9_12_optimization/checkpoints/best_checkpoint.pt` | 5.0 MB | `B83889AD4B813...BFA888` |
| `experiments/task_9_12_optimization/checkpoints/latest_checkpoint.pt` | 5.0 MB | `68B593AD99C20...E53E6` |
| `experiments/task_9_13_final_locked/checkpoints/aegis_quantum_ai_base.pt` | **9.9 MB** | `33399059E85B0...D54AD` |

> **NOTE**: `task_9_13_final_locked/checkpoints/aegis_quantum_ai_base.pt` is the **primary locked final checkpoint** — the largest at 9.9 MB, representing the locked research state.

### 1.5 Existing Dashboard Navigation
The `NavigationSidebar` in `app/dashboard/navigation.py` has 12 tabs defined in `NAV_ITEMS`:

```
dashboard | training | inference | experiments | benchmark | evaluation
datasets  | checkpoints | models | hardware | settings | logs
```

The `main_window.py` `DashboardWindow` maps each key to a dedicated dashboard widget page. **To add a new tab, both files require a 1-entry additive edit each.**

### 1.6 Existing API Routes (11 Router Modules under `/api/v1/`)
| Module | Prefix | Routes |
|---|---|---|
| `health` | _(none)_ | `GET /health` |
| `datasets` | `/datasets` | POST /upload, GET /, GET /{id}/statistics, GET /{id}/preview, GET /{id}, POST /{id}/preprocess, GET /{id}/processed, GET /processed/, DELETE /{id} |
| `preprocessing` | `/preprocessing` | POST /run, GET /status/{job_id}, GET /reports |
| `training` | `/training` | GET /status |
| `prediction` | `/prediction` | GET /model-info, POST /batch, POST /single |
| `quantum` | `/quantum` | GET /status |
| `experiments` | `/experiments` | GET / |
| `reports` | `/reports` | GET / |
| `analytics` | `/analytics` | GET /summary |
| `settings` | `/settings` | GET / |
| `system` | `/system` | GET /info |

### 1.7 Existing Test Suite
- **65 test files** in `tests/`
- Suite is large; estimated 1300+ individual test cases
- Results: *pending at time of plan generation* — see `BASELINE_MANIFEST.json` for updated summary

---

## 2. Files to CREATE (All New — No Existing File Touched)

### 2.1 Core Experiment Directory
```
experiments/cic_ids2017_comparative_evaluation/
├── BASELINE_MANIFEST.json                  ← ALREADY CREATED (this audit)
├── __init__.py
├── README.md
├── config/
│   ├── __init__.py
│   ├── dataset_config.py                   ← CIC-IDS-2017 feature schema & paths
│   └── comparison_config.py                ← Baseline model configs (RF, XGB, SVM, MLP)
├── data/
│   ├── __init__.py
│   ├── loader.py                           ← CIC-IDS-2017 CSV ingestion & streaming
│   ├── preprocessor.py                     ← Feature normalization, encoding
│   └── splitter.py                         ← Stratified train/val/test split
├── baselines/
│   ├── __init__.py
│   ├── random_forest.py
│   ├── xgboost_classifier.py
│   ├── svm_classifier.py
│   ├── mlp_classifier.py
│   └── baseline_runner.py                  ← Unified interface to run all baselines
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                          ← Accuracy, F1, precision, recall, ROC-AUC
│   ├── statistical_tests.py               ← McNemar, Wilcoxon, Bonferroni
│   └── report_generator.py                ← LaTeX/CSV table generation
├── pipeline/
│   ├── __init__.py
│   ├── run_comparison.py                   ← CLI entry point for full comparison run
│   └── result_collector.py                ← Aggregates baseline + Aegis results
└── results/                               ← Auto-generated output directory (gitignored data files)
    └── .gitkeep
```

### 2.2 New API Endpoint (new file only)
```
app/api/v1/comparisons.py                  ← NEW — CIC-IDS-2017 comparison API endpoints
```

Endpoints to implement:
- `GET /api/v1/comparisons/` — List all comparison runs
- `POST /api/v1/comparisons/run` — Trigger a new comparison experiment
- `GET /api/v1/comparisons/{run_id}` — Get results for a run
- `GET /api/v1/comparisons/{run_id}/report` — Download LaTeX/CSV report

### 2.3 New Dashboard Panel (new file only)
```
app/dashboard/comparison_dashboard.py      ← NEW — CIC-IDS-2017 Comparison tab widget
```

This is a PySide6 `QWidget` subclass following the existing dashboard pattern.

### 2.4 New Schemas (new files)
```
app/schemas/comparisons.py                 ← Pydantic schemas for comparison API
```

### 2.5 New Service (new file)
```
app/services/comparisons.py               ← Business logic for comparison runs
```

### 2.6 New Test Files (new files)
```
tests/test_cic_ids2017_comparison.py       ← Unit tests for the comparison pipeline
tests/test_comparison_api.py               ← API endpoint tests
tests/test_comparison_dashboard.py         ← Dashboard widget tests
```

---

## 3. Existing Files Requiring Minimal Additive Edits

Only **3 files** need minimal edits. All changes are **append/insert only** — no existing code is altered.

### 3.1 `app/api/router.py` ← **ADD 1 import + 1 include_router call**
**Why:** The central router aggregates all v1 modules. The new `comparisons.py` endpoint must be registered here.

**Change (additive only):**
```python
# At top: add one import line
from app.api.v1 import comparisons

# At bottom: add one include_router block
api_router.include_router(
    comparisons.router,
    prefix="/comparisons",
    tags=["Comparisons"]
)
```

**Risk:** LOW — purely additive; existing routes unaffected.

### 3.2 `app/dashboard/navigation.py` ← **ADD 1 tuple to NAV_ITEMS**
**Why:** `NAV_ITEMS` is the single source of truth for sidebar navigation buttons. A new entry is needed for the comparison tab.

**Change (additive only):**
```python
# In NAV_ITEMS list, append:
("comparison", "CIC-IDS Comparison", "📊"),
```

**Risk:** LOW — the button group is built dynamically from this list; adding an entry cannot break existing items.

### 3.3 `app/dashboard/main_window.py` ← **ADD 1 import + 1 dict entry**
**Why:** `DashboardWindow.pages` is the stacked widget registry. The new comparison page widget must be added.

**Changes (additive only):**
```python
# At top imports, add:
from app.dashboard.comparison_dashboard import ComparisonDashboard

# In self.pages dict, add:
"comparison": ComparisonDashboard(),
```

**Risk:** LOW — the stacked widget is built from `self.pages.items()`; appending does not reorder existing pages.

---

## 4. Stage-by-Stage Implementation Plan

### Stage 0 — Branch & Initial Commit (Day 0)
1. `git checkout -b research/cic-ids2017-comparison`
2. `git add .` and `git commit -m "chore: initial commit — baseline project state"`
   - **CRITICAL**: Do this before any new work so there is a rollback point.
3. Verify `BASELINE_MANIFEST.json` SHA-256 hashes against files.

**Risk:** MEDIUM — repo has no history. If branch creation fails, all changes are on `master` with no safety net.

---

### Stage 1 — Dataset Integration (Days 1–2)
Create:
- `experiments/cic_ids2017_comparative_evaluation/config/dataset_config.py`
- `experiments/cic_ids2017_comparative_evaluation/data/loader.py`
- `experiments/cic_ids2017_comparative_evaluation/data/preprocessor.py`
- `experiments/cic_ids2017_comparative_evaluation/data/splitter.py`

**Verification:** Unit tests in `tests/test_cic_ids2017_comparison.py` (data loading section).  
**Risk:** MEDIUM — CIC-IDS-2017 is a large dataset (~2.8M rows); streaming/chunked loading required to avoid OOM.

---

### Stage 2 — Baseline Models (Days 2–3)
Create:
- `experiments/cic_ids2017_comparative_evaluation/baselines/` (all files)

Run each baseline independently. Store results to `experiments/cic_ids2017_comparative_evaluation/results/`.  
**Verification:** `tests/test_cic_ids2017_comparison.py` baseline section.  
**Risk:** LOW-MEDIUM — standard sklearn/xgboost models; no existing code touched.

---

### Stage 3 — Evaluation & Report Generation (Day 3)
Create:
- `experiments/cic_ids2017_comparative_evaluation/evaluation/` (all files)
- `experiments/cic_ids2017_comparative_evaluation/pipeline/result_collector.py`

**Verification:** Statistical test outputs match expected ranges.  
**Risk:** LOW — purely analytical, no model modification.

---

### Stage 4 — API Integration (Day 4)
Create:
- `app/schemas/comparisons.py`
- `app/services/comparisons.py`
- `app/api/v1/comparisons.py`

Edit (additive only):
- `app/api/router.py` — add 1 import + 1 include_router

**Verification:** `tests/test_comparison_api.py` — test all 4 new endpoints.  
**Risk:** LOW — follows established pattern of existing v1 modules; router edit is minimal.

---

### Stage 5 — Dashboard Integration (Day 4–5)
Create:
- `app/dashboard/comparison_dashboard.py`

Edit (additive only):
- `app/dashboard/navigation.py` — add 1 NAV_ITEMS tuple
- `app/dashboard/main_window.py` — add 1 import + 1 pages dict entry

**Verification:** `tests/test_comparison_dashboard.py` — widget instantiation, navigation signal.  
**Risk:** LOW-MEDIUM — PySide6 widget must follow existing style conventions; mis-import could break dashboard startup.

---

### Stage 6 — CLI Pipeline Runner (Day 5)
Create:
- `experiments/cic_ids2017_comparative_evaluation/pipeline/run_comparison.py`

This is a standalone CLI script (argparse), no app imports required.  
**Verification:** Run `python experiments/cic_ids2017_comparative_evaluation/pipeline/run_comparison.py --dry-run`.  
**Risk:** LOW — isolated script with no existing code dependencies.

---

### Stage 7 — Integration Test & Final Report (Day 6)
1. Run full test suite: `python -m pytest tests/ -q`
2. Run comparison pipeline end-to-end
3. Verify BASELINE_MANIFEST checkpoint hashes unchanged
4. Generate final comparison report
5. Commit all new files on `research/cic-ids2017-comparison`

**Risk:** MEDIUM — full suite has 65 test files; any import side-effect from new modules could affect unrelated tests.

---

## 5. Risk Register

| # | Risk | Severity | Probability | Mitigation |
|---|---|---|---|---|
| R1 | **No git history** — cannot roll back if anything is corrupted | CRITICAL | HIGH | Make initial commit immediately (Stage 0) |
| R2 | **48k+ files, 32k in `experiments/`** — file I/O operations risk accidental write to wrong path | HIGH | MEDIUM | Use absolute path constants in all new code; write-protect manifest |
| R3 | **CIC-IDS-2017 dataset not present** in `datasets/raw/` | HIGH | HIGH | Loader must gracefully handle missing dataset; provide download instructions in README |
| R4 | **Dashboard import failure** — `comparison_dashboard.py` import error crashes the whole PySide6 app on startup | HIGH | LOW-MED | Wrap new page import in try/except in `main_window.py`; add smoke test |
| R5 | **Router collision** — `/comparisons` prefix overlapping existing routes | LOW | LOW | Verified: no existing `/comparisons` prefix in router.py |
| R6 | **Test suite regression** — new module imports affecting existing 65-file test suite | MEDIUM | LOW | Run full suite before and after each stage; Stage 7 is the gating check |
| R7 | **Checkpoint file integrity** — accidental overwrite of `.pt` files during experiment runs | CRITICAL | LOW | BASELINE_MANIFEST hashes serve as the integrity reference; add pre-run hash check in CLI |
| R8 | **`main.py` ambiguity** — both root `main.py` and `app/main.py` exist | LOW | LOW | Clarify which is the production entry point in README |

---

## 6. Protected File Index (DO NOT MODIFY)

The following files and directories must NOT be modified during implementation:

```
results/aegis_model.pt                                      ← Primary model checkpoint
experiments/task_9_12_optimization/checkpoints/             ← Optimization checkpoints
experiments/task_9_13_final_locked/                         ← FULLY LOCKED — final research state
experiments/task_9_14_final_forensic/                       ← Forensic audit artifacts
experiments/task_9_15_generalization/                       ← Generalization study
experiments/task_9_16_ieee_evidence/                        ← IEEE submission evidence
results/baselines/baseline_results.json                     ← Prior baseline reference
results/final_results.json                                  ← Final result record
artifacts/reproducibility/                                  ← Reproducibility bundle
```

Integrity verification command (run before and after any stage):
```powershell
Get-FileHash "results\aegis_model.pt" -Algorithm SHA256
# Expected: 4CF7F7B083D9716DF78F1DF7DBB07D3FB7EEFC722B8131E31E9A286843EB0677
Get-FileHash "experiments\task_9_13_final_locked\checkpoints\aegis_quantum_ai_base.pt" -Algorithm SHA256
# Expected: 33399059E85B0B30CEE3B6E88A09F1086CB143AC7E23D9B88DB32AD36A1D54AD
```

---

*End of ADD_ONLY_IMPLEMENTATION_PLAN.md*
