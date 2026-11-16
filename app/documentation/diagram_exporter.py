"""
Diagram Exporter Module for Aegis Quantum AI (Task 6.2 - Module 8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Multi-Format UML Serialization:
This module provides uniform export capabilities for UML diagrams into:
  - PlantUML (.puml)
  - Mermaid (.mmd / .md)
  - SVG (.svg)
  - PNG (.png)
  - PDF (.pdf)

It wraps matplotlib vector diagram rendering to guarantee zero external
binary dependencies (Graphviz/Java optional) while producing 300 DPI figures.
"""

import os
from typing import Dict, Any, Optional, List
import matplotlib.pyplot as plt

from app.documentation.documentation_utils import UMLMetadata, ensure_doc_dir
from app.core.logging import logger


class DiagramExporter:
    """
    Exports UML diagrams across 5 publication formats: PlantUML, Mermaid, SVG, PNG, PDF.
    """

    def __init__(self, output_dir: str = "docs/uml", dpi: int = 300) -> None:
        self.output_dir = ensure_doc_dir(output_dir)
        self.dpi = dpi

    def export_text_formats(
        self,
        diagram_id: str,
        plantuml_code: str,
        mermaid_code: str,
        metadata: Optional[UMLMetadata] = None,
    ) -> Dict[str, str]:
        """
        Exports PlantUML (.puml) and Mermaid (.mmd) text files.
        """
        paths: Dict[str, str] = {}

        # PlantUML
        puml_path = os.path.abspath(os.path.join(self.output_dir, f"{diagram_id}.puml"))
        with open(puml_path, "w", encoding="utf-8") as f:
            f.write(plantuml_code.strip() + "\n")
        paths["puml"] = puml_path

        # Mermaid
        mmd_path = os.path.abspath(os.path.join(self.output_dir, f"{diagram_id}.mmd"))
        with open(mmd_path, "w", encoding="utf-8") as f:
            f.write(mermaid_code.strip() + "\n")
        paths["mmd"] = mmd_path

        if metadata:
            metadata.file_paths.update(paths)

        logger.debug(f"[DiagramExporter] Exported PlantUML & Mermaid -> '{diagram_id}'")
        return paths

    def export_figure_formats(
        self,
        diagram_id: str,
        fig: plt.Figure,
        metadata: Optional[UMLMetadata] = None,
    ) -> Dict[str, str]:
        """
        Exports matplotlib diagram figure to SVG, PNG, and PDF.
        """
        paths: Dict[str, str] = {}
        formats = ["svg", "png", "pdf"]

        for fmt in formats:
            path = os.path.abspath(os.path.join(self.output_dir, f"{diagram_id}.{fmt}"))
            save_kwargs: Dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
            if fmt == "png":
                save_kwargs["dpi"] = self.dpi

            fig.savefig(path, format=fmt, **save_kwargs)
            paths[fmt] = path

        if metadata:
            metadata.file_paths.update(paths)

        logger.debug(f"[DiagramExporter] Exported SVG, PNG, PDF -> '{diagram_id}'")
        return paths

    def export_all(
        self,
        diagram_id: str,
        plantuml_code: str,
        mermaid_code: str,
        fig: plt.Figure,
        metadata: Optional[UMLMetadata] = None,
    ) -> Dict[str, str]:
        """
        Exports all 5 formats for a given diagram.
        """
        all_paths: Dict[str, str] = {}
        all_paths.update(self.export_text_formats(diagram_id, plantuml_code, mermaid_code, metadata))
        all_paths.update(self.export_figure_formats(diagram_id, fig, metadata))
        return all_paths
