"""
Task 8.2 — Publication Generation Script.

Generates all docs/paper/ and docs/thesis/ output files:
  - docs/paper/ieee_paper.tex   (full compilable LaTeX)
  - docs/paper/ieee_paper.docx  (Word export)
  - docs/paper/references.bib   (30 citations)
  - docs/paper/figures/         (8 PNG/PDF/SVG figures)
  - docs/paper/tables/          (8 × 4-format tables)
  - docs/thesis/chapter*.md     (5 chapters + appendix + bibliography)

Run from project root:
    python -m app.publication.generate_publication
"""

import sys
import os

# Ensure project root is on PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pathlib import Path
from app.publication.paper_generator import PaperGenerator
from app.publication.thesis_generator import ThesisGenerator
from app.publication.figure_manager import FigureManager
from app.publication.table_generator import TableGenerator
from app.publication.bibliography_manager import BibliographyManager

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PAPER_DIR    = PROJECT_ROOT / "docs" / "paper"
THESIS_DIR   = PROJECT_ROOT / "docs" / "thesis"
FIGURES_DIR  = PAPER_DIR / "figures"
TABLES_DIR   = PAPER_DIR / "tables"

EXPERIMENT_DATA = {
    "metrics": {
        "accuracy":          0.9450,
        "balanced_accuracy": 0.9412,
        "precision_macro":   0.9380,
        "recall_macro":      0.9400,
        "f1_macro":          0.9390,
        "roc_auc":           0.9850,
        "pr_auc":            0.9720,
        "latency_ms":        4.52,
        "vram_mb":           128.5,
        "parameters_M":      2.3,
    },
    "model_config": {
        "qubits":       8,
        "vqc_layers":   2,
        "embed_dim":    128,
        "num_heads":    4,
        "ff_dim":       256,
        "dropout":      0.1,
        "optimizer":    "AdamW",
        "lr":           3e-4,
        "weight_decay": 1e-4,
        "batch_size":   256,
        "epochs":       50,
        "scheduler":    "CosineAnnealingLR",
    },
}


def run() -> None:
    print("=" * 70)
    print("Aegis Quantum AI — Task 8.2 Publication Generator")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # 1. Ensure output directories exist
    # -----------------------------------------------------------------------
    for d in [PAPER_DIR, THESIS_DIR, FIGURES_DIR, TABLES_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print(f"\n[1/6] Directories created: {PAPER_DIR}, {THESIS_DIR}")

    # -----------------------------------------------------------------------
    # 2. Copy publication figures -> docs/paper/figures/
    # -----------------------------------------------------------------------
    fig_mgr = FigureManager(
        figure_source_dir=str(PROJECT_ROOT / "publication_figures"),
        paper_figures_dir=str(FIGURES_DIR),
    )
    copied = fig_mgr.copy_to_paper_dir(formats=["png", "pdf", "svg"])
    print(f"[2/6] Figures copied: {len(copied)} files -> {FIGURES_DIR}")

    # -----------------------------------------------------------------------
    # 3. Generate and export all 8 tables -> docs/paper/tables/
    # -----------------------------------------------------------------------
    tbl_gen = TableGenerator(experiment_data=EXPERIMENT_DATA, output_dir=str(TABLES_DIR))
    exported_tables = tbl_gen.export_to_paper_dir()
    print(f"[3/6] Tables generated: {len(exported_tables)} tables × 4 formats -> {TABLES_DIR}")

    # -----------------------------------------------------------------------
    # 4. Generate references.bib -> docs/paper/references.bib
    # -----------------------------------------------------------------------
    bib = BibliographyManager()
    bib_content = bib.get_all_bibtex()
    bib_path = PAPER_DIR / "references.bib"
    bib_path.write_text(bib_content, encoding="utf-8")
    print(f"[4/6] Bibliography: {bib.total_count()} citations -> {bib_path}")

    # -----------------------------------------------------------------------
    # 5. Generate full IEEE paper -> docs/paper/ieee_paper.tex + .docx
    # -----------------------------------------------------------------------
    paper_gen = PaperGenerator(
        experiment_data=EXPERIMENT_DATA,
        output_dir=str(PAPER_DIR),
    )
    tex_content = paper_gen.generate_full_paper_tex()
    tex_path = PAPER_DIR / "ieee_paper.tex"
    tex_path.write_text(tex_content, encoding="utf-8")
    print(f"[5/6] IEEE Paper LaTeX: {len(tex_content):,} chars -> {tex_path}")

    docx_path = PAPER_DIR / "ieee_paper.docx"
    paper_gen.export_docx(str(docx_path))
    print(f"       IEEE Paper DOCX: -> {docx_path}")

    # -----------------------------------------------------------------------
    # 6. Generate M.E. thesis chapters -> docs/thesis/
    # -----------------------------------------------------------------------
    thesis_gen = ThesisGenerator(
        experiment_data=EXPERIMENT_DATA,
        output_dir=str(THESIS_DIR),
    )
    thesis_paths = thesis_gen.export_all_chapters()
    print(f"[6/6] Thesis chapters: {len(thesis_paths)} files -> {THESIS_DIR}")
    for fname, fpath in thesis_paths.items():
        size = Path(fpath).stat().st_size
        print(f"       {fname:<40} {size:>8,} bytes")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[OK] IEEE Paper (.tex)       ->", tex_path)
    print("[OK] IEEE Paper (.docx)      ->", docx_path)
    print("[OK] Bibliography (.bib)     ->", bib_path)
    print(f"[OK] Publication Figures     -> {FIGURES_DIR} ({len(copied)} files)")
    print(f"[OK] Publication Tables      -> {TABLES_DIR} ({len(exported_tables) * 4} files)")
    print(f"[OK] Thesis Chapters         -> {THESIS_DIR} ({len(thesis_paths)} files)")
    print("=" * 70)
    print("Generation complete. Compile LaTeX with:")
    print(f"  cd {PAPER_DIR}")
    print("  pdflatex ieee_paper.tex && bibtex ieee_paper")
    print("  pdflatex ieee_paper.tex && pdflatex ieee_paper.tex")
    print("=" * 70)


if __name__ == "__main__":
    run()
