"""
Comprehensive Unit & Integration Tests for Task 6.6
— IEEE Results Generation & Publication Toolkit.
"""

import os
import tempfile
import pytest
import numpy as np
import matplotlib.pyplot as plt

from app.publication import (
    PublicationManager,
    IEEETableGenerator,
    IEEEFigureGenerator,
    LatexGenerator,
    ManuscriptGenerator,
    CitationManager,
    CitationRecord,
    ExperimentSummaryGenerator,
    PublicationValidator,
    escape_latex,
    format_number,
    format_table_latex,
    format_table_markdown,
    format_table_html,
    format_reference_ieee,
    serialize_publication_data,
    FigureMetadata,
    IEEEStyleConfig,
    IEEE_COLORS,
)


@pytest.fixture
def tmp_output_dir(tmp_path):
    d = str(tmp_path / "pub_toolkit_output")
    os.makedirs(d, exist_ok=True)
    return d


@pytest.fixture
def sample_metrics():
    return {
        "accuracy": 0.9450,
        "balanced_accuracy": 0.9412,
        "precision_macro": 0.9380,
        "recall_macro": 0.9400,
        "f1_macro": 0.9390,
        "roc_auc": 0.9850,
        "pr_auc": 0.9720,
        "latency_ms": 4.52,
        "vram_mb": 128.5,
    }


# ============================================================================
# 1. PUBLICATION UTILITIES TESTS
# ============================================================================

class TestPublicationUtilsTask66:
    """Tests for Task 6.6 publication utility functions."""

    def test_escape_latex_special_chars(self):
        raw = "Loss_value & accuracy % (95% CI) #1 {test_var} ~ ^ \\"
        escaped = escape_latex(raw)

        assert r"\_" in escaped
        assert r"\&" in escaped
        assert r"\%" in escaped
        assert r"\#" in escaped
        assert r"\{" in escaped
        assert r"\}" in escaped
        assert r"\textasciitilde{}" in escaped

    def test_format_number_precision_and_scientific(self):
        assert format_number(10) == "10"
        assert format_number(0.94567, precision=4) == "0.9457"
        assert "e-" in format_number(0.0000123, precision=3)

    def test_format_reference_ieee(self):
        ref = format_reference_ieee(
            authors=["A. Scientist", "B. Researcher"],
            title="Quantum Neural Threat Detection",
            journal_or_conf="IEEE Trans. Inf. Forensics Security",
            year=2026,
            volume="21",
            pages="100-112",
            doi="10.1109/TIFS.2026.123456",
        )
        assert "A. Scientist, B. Researcher" in ref
        assert "Quantum Neural Threat Detection" in ref
        assert "IEEE Trans. Inf. Forensics Security" in ref
        assert "doi: 10.1109/TIFS.2026.123456" in ref

    def test_serialize_publication_data(self):
        raw = {
            "arr": np.array([1, 2, 3]),
            "float_val": np.float64(0.95),
            "int_val": np.int32(10),
        }
        clean = serialize_publication_data(raw)
        assert isinstance(clean["arr"], list)
        assert isinstance(clean["float_val"], float)
        assert isinstance(clean["int_val"], int)


# ============================================================================
# 2. IEEE TABLE GENERATOR TESTS
# ============================================================================

class TestIEEETableGenerator:
    """Tests for IEEETableGenerator across LaTeX, CSV, MD, and HTML."""

    def test_generate_metrics_table(self, sample_metrics):
        tables = IEEETableGenerator.generate_metrics_table(sample_metrics)
        assert "latex" in tables
        assert "markdown" in tables
        assert "html" in tables
        assert "csv" in tables

        assert r"\begin{table}" in tables["latex"]
        assert "| Metric |" in tables["markdown"]
        assert "<table>" in tables["html"]
        assert "Accuracy" in tables["csv"]

    def test_generate_cross_validation_table(self):
        folds = [
            {"fold": 1, "accuracy": 0.92, "macro_f1": 0.91, "precision_macro": 0.92, "recall_macro": 0.90, "val_loss": 0.15},
            {"fold": 2, "accuracy": 0.94, "macro_f1": 0.93, "precision_macro": 0.94, "recall_macro": 0.92, "val_loss": 0.12},
        ]
        tables = IEEETableGenerator.generate_cross_validation_table(folds)
        assert r"\begin{tabular}" in tables["latex"]
        assert "Fold 1" in tables["csv"]

    def test_generate_statistical_tests_table(self):
        tests = [
            {"test_name": "Paired t-test", "statistic": 4.52, "p_value": 0.0012, "effect_size_type": "Cohen's d", "effect_size": 1.25, "decision": "reject_null"}
        ]
        tables = IEEETableGenerator.generate_statistical_tests_table(tests)
        assert "Paired t-test" in tables["markdown"]

    def test_generate_ablation_table(self):
        ablation = [
            {"importance_rank": 1, "component_removed": "Quantum Encoder", "target_metric": "accuracy", "ablated_model_score": 0.81, "performance_drop_pct": 14.2}
        ]
        tables = IEEETableGenerator.generate_ablation_table(ablation)
        assert "Quantum Encoder" in tables["latex"]

    def test_generate_model_comparison_table(self):
        board = [
            {"rank": 1, "model_name": "Aegis Research", "score": 0.95, "relative_improvement_pct": 7.5, "latency_ms": 4.5}
        ]
        tables = IEEETableGenerator.generate_model_comparison_table(board)
        assert "Aegis Research" in tables["csv"]


# ============================================================================
# 3. IEEE FIGURE GENERATOR TESTS
# ============================================================================

class TestIEEEFigureGenerator:
    """Tests for IEEEFigureGenerator."""

    def test_plot_roc_curve(self, tmp_output_dir):
        gen = IEEEFigureGenerator(output_dir=tmp_output_dir, dpi=150)
        fpr = np.array([0.0, 0.1, 0.2, 1.0])
        tpr = np.array([0.0, 0.8, 0.9, 1.0])

        meta = gen.plot_roc_curve(fpr, tpr, auc_score=0.95, base_name="test_roc")

        assert os.path.exists(meta.file_paths["png"])
        assert os.path.exists(meta.file_paths["pdf"])
        assert os.path.exists(meta.file_paths["svg"])

    def test_plot_loss_curves(self, tmp_output_dir):
        gen = IEEEFigureGenerator(output_dir=tmp_output_dir, dpi=150)
        train_l = [0.9, 0.5, 0.3, 0.2]
        val_l = [0.95, 0.55, 0.35, 0.25]

        meta = gen.plot_loss_curves(train_l, val_l, base_name="test_loss")
        assert os.path.exists(meta.file_paths["png"])

    def test_plot_radar_chart(self, tmp_output_dir):
        gen = IEEEFigureGenerator(output_dir=tmp_output_dir, dpi=150)
        cats = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        vals = {"Aegis": [0.95, 0.94, 0.93, 0.94, 0.98]}

        meta = gen.plot_radar_chart(cats, vals, base_name="test_radar")
        assert os.path.exists(meta.file_paths["png"])

    def test_plot_bar_comparison(self, tmp_output_dir):
        gen = IEEEFigureGenerator(output_dir=tmp_output_dir, dpi=150)
        cats = ["Aegis", "Transformer", "MLP"]
        scores = [4.5, 8.2, 12.1]

        meta = gen.plot_bar_comparison(cats, scores, title="Latency Comparison", ylabel="ms", base_name="test_bar")
        assert os.path.exists(meta.file_paths["png"])


# ============================================================================
# 4. LATEX GENERATOR TESTS
# ============================================================================

class TestLatexGenerator:
    """Tests for LatexGenerator engine."""

    def test_generate_figure_environment(self):
        tex = LatexGenerator.generate_figure_environment(
            image_path="figures/fig1.pdf",
            caption="System Architecture Overview",
            label="fig:arch",
        )
        assert r"\begin{figure}" in tex
        assert r"\includegraphics" in tex
        assert r"\caption{System Architecture Overview}" in tex
        assert r"\label{fig:arch}" in tex

    def test_generate_equation_environment(self):
        tex = LatexGenerator.generate_equation_environment(
            latex_math=r"E = mc^2",
            label="eq:energy",
        )
        assert r"\begin{equation}" in tex
        assert r"E = mc^2" in tex
        assert r"\label{eq:energy}" in tex

    def test_generate_algorithm_environment(self):
        tex = LatexGenerator.generate_algorithm_environment(
            title="Aegis Threat Detection Workflow",
            steps=["Extract features X", "Measure quantum state", "Classify threat"],
            inputs=["Network flow batch X"],
            outputs=["Threat label y"],
        )
        assert r"\begin{algorithm}" in tex
        assert r"\REQUIRE Network flow batch X" in tex
        assert r"\STATE Measure quantum state" in tex

    def test_generate_appendix_and_bibliography(self):
        app_tex = LatexGenerator.generate_appendix("Mathematical Proofs", ["Proof of Theorem 1..."])
        bib_tex = LatexGenerator.generate_bibliography_section("references.bib")

        assert r"\appendices" in app_tex
        assert r"\bibliographystyle{IEEEtran}" in bib_tex


# ============================================================================
# 5. MANUSCRIPT GENERATOR TESTS
# ============================================================================

class TestManuscriptGenerator:
    """Tests for ManuscriptGenerator skeleton assembler."""

    def test_generate_sections_and_zero_fabrication(self, sample_metrics):
        manu = ManuscriptGenerator(experiment_data={"metrics": sample_metrics})

        abstract = manu.generate_abstract()
        results = manu.generate_results_section()
        full_draft = manu.generate_complete_manuscript_draft()

        assert "0.9450" in abstract  # Uses empirical accuracy
        assert "0.9850" in abstract  # Uses empirical ROC-AUC
        assert r"\section{Methodology}" in full_draft
        assert r"\section{Threats to Validity}" in full_draft
        assert r"\section{Conclusion and Future Work}" in full_draft


# ============================================================================
# 6. CITATION MANAGER TESTS
# ============================================================================

class TestCitationManager:
    """Tests for CitationManager reference engine."""

    def test_citation_manager_workflow(self):
        mgr = CitationManager()

        c1 = CitationRecord(
            key="aegis2026",
            title="Aegis Quantum AI Framework",
            authors=["A. Scientist"],
            journal_or_conf="IEEE TIFS",
            year=2026,
            doi="10.1109/TIFS.2026.1",
        )
        c2 = CitationRecord(
            key="aegis2026_dup",
            title="Aegis Quantum AI Framework",
            authors=["A. Scientist"],
            journal_or_conf="IEEE TIFS",
            year=2026,
        )

        mgr.add_citation(c1)
        mgr.add_citation(c2)

        assert mgr.get_citation("aegis2026") is not None
        dups = mgr.detect_duplicates()
        assert len(dups) == 1

        val = mgr.validate_reference("aegis2026")
        assert val["valid"] is True
        assert val["has_doi"] is True

        bib = mgr.export_bibtex_file()
        assert "@article{aegis2026," in bib

        stats = mgr.get_citation_statistics()
        assert stats["total_citations"] == 2


# ============================================================================
# 7. EXPERIMENT SUMMARY & PUBLICATION VALIDATOR TESTS
# ============================================================================

class TestSummaryAndValidator:
    """Tests for ExperimentSummaryGenerator and PublicationValidator."""

    def test_experiment_summary_generator(self, sample_metrics):
        summary = ExperimentSummaryGenerator.generate_summary(
            model_config={"qubits": 8, "layers": 2},
            evaluation_results={"metrics": sample_metrics},
        )
        assert summary["environment"]["pytorch_version"] != ""
        assert summary["model_config"]["qubits"] == 8

        txt = ExperimentSummaryGenerator.generate_text_summary(summary)
        assert "AEGIS QUANTUM AI EXPERIMENT SUMMARY" in txt

    def test_publication_validator(self, sample_metrics):
        pkg = {
            "figures": {"fig1": {}},
            "tables": {"tab1": {}},
            "citations": {"ref1": {}},
            "experiment_summary": {"environment": {"os": "Win"}},
            "statistical_tests": [{"test": "t-test"}],
            "benchmarks": [{"model": "baseline"}],
        }

        res = PublicationValidator.validate_publication_package(pkg)
        assert isinstance(res["readiness_score_pct"], float)
        assert res["readiness_score_pct"] > 50.0


# ============================================================================
# 8. MASTER PUBLICATION MANAGER INTEGRATION TESTS
# ============================================================================

class TestPublicationManagerIntegration:
    """End-to-End integration test for PublicationManager."""

    def test_master_publication_manager(self, sample_metrics, tmp_output_dir):
        mgr = PublicationManager(output_dir=tmp_output_dir, dpi=150)

        exp_summary = ExperimentSummaryGenerator.generate_summary(
            model_config={"qubits": 8},
            evaluation_results={"metrics": sample_metrics},
        )

        stat_tests = [
            {"test_name": "Paired t-test", "statistic": 3.45, "p_value": 0.002, "effect_size_type": "Cohen's d", "effect_size": 1.1, "decision": "reject_null"}
        ]

        pkg = mgr.generate_publication_package(
            experiment_summary=exp_summary,
            statistical_tests=stat_tests,
        )

        assert os.path.exists(os.path.join(tmp_output_dir, "publication_package.json"))
        assert os.path.exists(os.path.join(tmp_output_dir, "tables", "metrics.tex"))
        assert os.path.exists(os.path.join(tmp_output_dir, "tables", "metrics.csv"))
        assert os.path.exists(os.path.join(tmp_output_dir, "manuscript", "manuscript_draft.tex"))
        assert pkg["validation"]["readiness_score_pct"] > 50.0
