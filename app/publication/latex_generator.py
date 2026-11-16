r"""
LaTeX Generator Module for Aegis Quantum AI (Task 6.6 - Module 4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
IEEEtran LaTeX Code Generation Engine:
Constructs fully compliant IEEEtran LaTeX snippets:
- Figure environments with high-resolution image paths
- Table environments with booktabs formatting
- Mathematical equations & formulation environments
- Pseudo-code algorithm environments (`\begin{algorithm}`)
- Cross-references (`\ref{}`, `\label{}`)
- Appendix section snippets & Bibliography placeholders (`\bibliography{}`)
"""

from typing import Dict, Any, List, Optional
from app.publication.publication_utils import escape_latex, format_caption, format_table_latex


class LatexGenerator:
    """
    IEEEtran LaTeX Code Generator engine.
    """

    @classmethod
    def generate_figure_environment(
        cls,
        image_path: str,
        caption: str,
        label: str,
        width: str = r"0.48\textwidth",
        double_column: bool = False,
    ) -> str:
        """Generates LaTeX figure or figure* environment snippet."""
        env = "figure*" if double_column else "figure"
        clean_path = image_path.replace("\\", "/")

        lines = [
            f"\\begin{{{env}}}[htbp]",
            "\\centering",
            f"\\includegraphics[width={width}]{{{clean_path}}}",
            f"\\caption{{{escape_latex(caption)}}}",
            f"\\label{{{label}}}",
            f"\\end{{{env}}}",
        ]
        return "\n".join(lines)

    @classmethod
    def generate_equation_environment(
        cls,
        latex_math: str,
        label: Optional[str] = None,
    ) -> str:
        """Generates equation environment snippet."""
        lines = ["\\begin{equation}"]
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(f"  {latex_math}")
        lines.append("\\end{equation}")
        return "\n".join(lines)

    @classmethod
    def generate_algorithm_environment(
        cls,
        title: str,
        steps: List[str],
        inputs: List[str],
        outputs: List[str],
        label: str = "alg:aegis_workflow",
    ) -> str:
        """Generates LaTeX algorithm environment snippet."""
        lines = [
            "\\begin{algorithm}[htbp]",
            f"\\caption{{{escape_latex(title)}}}",
            f"\\label{{{label}}}",
            "\\begin{algorithmic}[1]",
            f"\\REQUIRE {', '.join([escape_latex(i) for i in inputs])}",
            f"\\ENSURE {', '.join([escape_latex(o) for o in outputs])}",
        ]

        for s in steps:
            lines.append(f"  \\STATE {escape_latex(s)}")

        lines.extend([
            "\\end{algorithmic}",
            "\\end{algorithm}",
        ])
        return "\n".join(lines)

    @classmethod
    def generate_appendix(cls, title: str, content_paragraphs: List[str]) -> str:
        """Generates Appendix section snippet."""
        lines = [
            "\\appendices",
            f"\\section{{{escape_latex(title)}}}",
        ]
        for p in content_paragraphs:
            lines.append(escape_latex(p) + "\n")
        return "\n".join(lines)

    @classmethod
    def generate_bibliography_section(cls, bib_filename: str = "references.bib") -> str:
        """Generates IEEEtran bibliography section snippet."""
        lines = [
            "\\bibliographystyle{IEEEtran}",
            f"\\bibliography{{{bib_filename}}}",
        ]
        return "\n".join(lines)
