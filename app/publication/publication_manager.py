"""
Publication Manager Module for Aegis Quantum AI (Task 6.6 - Module 1).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Master Publication Package Orchestrator:
Orchestrates end-to-end generation of IEEE publication packages:
- Aggregates single or multi-experiment outputs
- Generates publication tables (LaTeX, CSV, MD, HTML)
- Generates high-res publication figures (300/600 DPI; PNG, SVG, PDF, EPS)
- Assembles complete IEEEtran LaTeX manuscript skeletons
- Manages BibTeX & IEEE reference citations
- Validates publication package readiness score
"""

import json
import os
from typing import Dict, Any, List, Optional, Union

from app.publication.publication_utils import serialize_publication_data, save_metadata_index
from app.publication.ieee_table_generator import IEEETableGenerator
from app.publication.ieee_figure_generator import IEEEFigureGenerator
from app.publication.latex_generator import LatexGenerator
from app.publication.manuscript_generator import ManuscriptGenerator
from app.publication.citation_manager import CitationManager
from app.publication.experiment_summary import ExperimentSummaryGenerator
from app.publication.publication_validator import PublicationValidator
from app.core.logging import logger


class PublicationManager:
    """
    Master Publication Manager orchestrating publication package generation and export.
    """

    def __init__(
        self,
        output_dir: str = "results/publication_package",
        dpi: int = 300,
        preset: str = "single_column",
    ) -> None:
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.fig_dir = os.path.join(self.output_dir, "figures")
        self.tables_dir = os.path.join(self.output_dir, "tables")
        self.manuscript_dir = os.path.join(self.output_dir, "manuscript")

        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.tables_dir, exist_ok=True)
        os.makedirs(self.manuscript_dir, exist_ok=True)

        self.figure_gen = IEEEFigureGenerator(output_dir=self.fig_dir, dpi=dpi, preset=preset)
        self.citation_mgr = CitationManager()

    def generate_publication_package(
        self,
        experiment_summary: Dict[str, Any],
        statistical_tests: Optional[List[Dict[str, Any]]] = None,
        ablation_results: Optional[List[Dict[str, Any]]] = None,
        model_comparison: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Orchestrates full publication artifact generation for an experiment package.
        """
        logger.info(f"[PublicationManager] Generating publication package in '{self.output_dir}'...")

        eval_res = experiment_summary.get("evaluation_results", {})
        metrics = eval_res.get("metrics", eval_res)

        # 1. Generate Tables
        tables = {}
        if metrics and isinstance(metrics, dict):
            tables["metrics"] = IEEETableGenerator.generate_metrics_table(metrics)
        if statistical_tests:
            tables["statistical_tests"] = IEEETableGenerator.generate_statistical_tests_table(statistical_tests)
        if ablation_results:
            tables["ablation_study"] = IEEETableGenerator.generate_ablation_table(ablation_results)
        if model_comparison:
            tables["model_comparison"] = IEEETableGenerator.generate_model_comparison_table(model_comparison)

        # 2. Export Tables to Files
        exported_table_paths = {}
        for t_name, t_data in tables.items():
            tex_path = os.path.join(self.tables_dir, f"{t_name}.tex")
            csv_path = os.path.join(self.tables_dir, f"{t_name}.csv")
            md_path = os.path.join(self.tables_dir, f"{t_name}.md")

            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(t_data.get("latex", ""))
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(t_data.get("csv", ""))
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(t_data.get("markdown", ""))

            exported_table_paths[t_name] = {"tex": tex_path, "csv": csv_path, "md": md_path}

        # 3. Generate Figures
        fig_metadata_list = []
        if metrics and isinstance(metrics, dict):
            # Bar comparison
            cats = list(metrics.keys())[:5]
            vals = [float(metrics[c]) for c in cats]
            meta = self.figure_gen.plot_bar_comparison(cats, vals, base_name="fig_metrics_summary")
            fig_metadata_list.append(meta)

        save_metadata_index(fig_metadata_list, self.fig_dir)

        # 4. Generate Manuscript Skeleton
        manu_gen = ManuscriptGenerator(experiment_data={"metrics": metrics})
        manuscript_draft = manu_gen.generate_complete_manuscript_draft()
        manuscript_path = os.path.join(self.manuscript_dir, "manuscript_draft.tex")
        with open(manuscript_path, "w", encoding="utf-8") as f:
            f.write(manuscript_draft)

        # 5. Assemble Package Dict
        pkg = {
            "experiment_summary": experiment_summary,
            "tables": tables,
            "exported_table_paths": exported_table_paths,
            "figures": {m.figure_id: m.to_dict() for m in fig_metadata_list},
            "manuscript_path": manuscript_path,
            "citations": {k: c.to_ieee_string() for k, c in self.citation_mgr.citations.items()},
            "statistical_tests": statistical_tests,
        }

        # 6. Validate Package
        validation = PublicationValidator.validate_publication_package(pkg)
        pkg["validation"] = validation

        # Save package summary JSON
        pkg_json_path = os.path.join(self.output_dir, "publication_package.json")
        with open(pkg_json_path, "w", encoding="utf-8") as f:
            json.dump(serialize_publication_data(pkg), f, indent=4)

        logger.info(f"[PublicationManager] Completed publication package. Readiness Score: {validation['readiness_score_pct']}%")
        return pkg
