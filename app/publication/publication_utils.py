r"""
Publication Utilities Module for Aegis Quantum AI (Tasks 6.1 + 6.6).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
IEEE Publication Standards:
This module implements the IEEE style guide requirements for manuscript figures and tables:
  - **Resolution**: ≥ 300 DPI for raster formats (PNG/EPS), 600 DPI for camera-ready submissions.
  - **Fonts**: Times New Roman (or DejaVu Serif fallback) at 8–10 pt for axis labels and 9–11 pt for titles.
  - **Color**: IEEE recommends color-blind-friendly palettes; we use the curated ``IEEE_COLORS`` palette.
  - **LaTeX Escaping & Formatting**: Escape special characters (`_`, `%`, `$`, `&`, `#`, `{`, `}`, `~`, `^`, `\`).
  - **Table & Caption Formatting**: Standardized LaTeX, Markdown, and HTML table generators for IEEEtran.
"""

import json
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CI use
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

from app.core.logging import logger

# ---------------------------------------------------------------------------
# IEEE colour palette (CMYK-safe, colour-blind accessible)
# ---------------------------------------------------------------------------

IEEE_COLORS = {
    "blue":       "#1f77b4",
    "orange":     "#ff7f0e",
    "green":      "#2ca02c",
    "red":        "#d62728",
    "purple":     "#9467bd",
    "brown":      "#8c564b",
    "pink":       "#e377c2",
    "gray":       "#7f7f7f",
    "olive":      "#bcbd22",
    "cyan":       "#17becf",
    "navy":       "#003366",
    "dark_green": "#1a5c1a",
    "dark_red":   "#7f0000",
    "light_blue": "#aec7e8",
    "light_orange": "#ffbb78",
}

IEEE_COLOR_LIST = list(IEEE_COLORS.values())

# ---------------------------------------------------------------------------
# IEEE figure size presets (inches)
# ---------------------------------------------------------------------------

IEEE_FIGURE_SIZES = {
    "single_column":  (3.5, 2.625),     # 3.5 × 2.625 in
    "double_column":  (7.16, 5.37),     # 7.16 × 5.37 in
    "wide":           (7.16, 3.5),
    "square":         (3.5, 3.5),
    "tall":           (3.5, 5.0),
    "large_square":   (7.16, 7.16),
}

# ---------------------------------------------------------------------------
# IEEE DPI settings
# ---------------------------------------------------------------------------

IEEE_DPI = {
    "draft":        150,
    "submission":   300,
    "camera_ready": 600,
}

# ---------------------------------------------------------------------------
# FigureMetadata
# ---------------------------------------------------------------------------

@dataclass
class FigureMetadata:
    """Metadata record for a generated publication figure."""

    figure_id: str
    figure_number: int
    title: str
    caption: str = ""
    file_paths: Dict[str, str] = field(default_factory=dict)
    dpi: int = 300
    preset: str = "single_column"
    width_in: float = 3.5
    height_in: float = 2.625
    section_ref: str = ""
    latex_snippet: str = ""
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts metadata to dictionary."""
        return asdict(self)


# ---------------------------------------------------------------------------
# IEEEStyleConfig
# ---------------------------------------------------------------------------

@dataclass
class IEEEStyleConfig:
    """Style configuration for IEEE publication plots."""

    dpi: int = 300
    output_dir: str = ""
    use_cmyk: bool = False
    font_family: str = "serif"
    serif_fonts: List[str] = field(
        default_factory=lambda: ["Times New Roman", "Times", "DejaVu Serif", "Computer Modern"]
    )
    font_size_axis: int = 8
    font_size_title: int = 10
    font_size_legend: int = 8
    font_size_tick: int = 7
    line_width: float = 1.0
    line_width_data: float = 1.2
    line_width_grid: float = 0.5
    grid_alpha: float = 0.3
    use_latex_rendering: bool = False


def apply_ieee_style(config: Optional[IEEEStyleConfig] = None) -> IEEEStyleConfig:
    """Applies IEEE publication aesthetic settings to Matplotlib global rcParams."""
    cfg = config or IEEEStyleConfig()

    plt.rcParams.update({
        "figure.dpi": cfg.dpi,
        "savefig.dpi": cfg.dpi,
        "font.family": cfg.font_family,
        "font.serif": cfg.serif_fonts,
        "axes.labelsize": cfg.font_size_axis,
        "axes.titlesize": cfg.font_size_title,
        "legend.fontsize": cfg.font_size_legend,
        "xtick.labelsize": cfg.font_size_tick,
        "ytick.labelsize": cfg.font_size_tick,
        "lines.linewidth": cfg.line_width_data,
        "axes.linewidth": 0.8,
        "grid.linewidth": cfg.line_width_grid,
        "grid.alpha": cfg.grid_alpha,
        "figure.autolayout": True,
        "text.usetex": cfg.use_latex_rendering,
    })

    return cfg


def export_figure(
    fig: plt.Figure,
    output_dir: str,
    base_name: str,
    formats: Optional[List[str]] = None,
    dpi: int = 300,
    metadata: Optional[Any] = None,
) -> Dict[str, str]:
    """Exports Matplotlib figure into multiple file formats (PNG, SVG, PDF, EPS)."""
    os.makedirs(output_dir, exist_ok=True)
    fmts = formats or ["png", "pdf", "svg"]
    saved_paths = {}

    for fmt in fmts:
        filepath = os.path.join(output_dir, f"{base_name}.{fmt}")
        fig.savefig(filepath, format=fmt, dpi=dpi, bbox_inches="tight")
        saved_paths[fmt] = filepath

    if metadata is not None and hasattr(metadata, "file_paths"):
        metadata.file_paths = saved_paths

    logger.debug(f"[export_figure] Saved '{base_name}' in formats: {list(saved_paths.keys())}")
    return saved_paths


def save_metadata_index(
    metadata_list: List[FigureMetadata],
    output_dir: str,
    filename: str = "figure_index.json",
) -> str:
    """Saves list of FigureMetadata objects to index JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    data = {
        "total_figures": len(metadata_list),
        "figures": [m.to_dict() for m in metadata_list],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    return path


# ============================================================================
# Task 6.6 Formatting & LaTeX Utilities
# ============================================================================

LATEX_REPLACEMENTS = [
    ("\\", r"\textbackslash{}"),
    ("_", r"\_"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("&", r"\&"),
    ("#", r"\#"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
]


def escape_latex(text: str) -> str:
    """Escapes special LaTeX reserved characters in plain string."""
    if not isinstance(text, str):
        text = str(text)

    for orig, repl in LATEX_REPLACEMENTS:
        text = text.replace(orig, repl)
    return text


def format_number(val: Union[int, float], precision: int = 4, scientific: bool = False) -> str:
    """Formats numerical value for publication tables."""
    if isinstance(val, (int, np.integer)):
        return str(val)
    elif isinstance(val, (float, np.floating)):
        if scientific or (abs(val) > 0 and (abs(val) < 1e-3 or abs(val) >= 1e5)):
            return f"{val:.{precision}e}"
        return f"{val:.{precision}f}"
    return str(val)


def format_caption(title: str, label: str, description: str = "") -> str:
    """Formats LaTeX caption with label."""
    escaped_title = escape_latex(title)
    escaped_desc = f" {escape_latex(description)}" if description else ""
    return f"\\caption{{{escaped_title}.{escaped_desc}}}\n\\label{{{label}}}"


def build_caption(figure_number: int, title: str, description: str = "") -> str:
    """Task 6.1 backward compatible alias for formatting captions."""
    desc_str = f" {description}" if description else ""
    return f"Fig. {figure_number}. {title}.{desc_str}"


def add_figure_label(obj: Any, label: str = "(a)", loc: Tuple[float, float] = (0.02, 0.95)) -> None:
    """Task 6.1 backward compatible helper to overlay figure panel labels."""
    if hasattr(obj, "transAxes"):
        obj.text(loc[0], loc[1], label, transform=obj.transAxes, fontsize=9, fontweight="bold")
    elif hasattr(obj, "transFigure"):
        obj.text(loc[0], loc[1], label, transform=obj.transFigure, fontsize=9, fontweight="bold")
    elif hasattr(obj, "text"):
        obj.text(loc[0], loc[1], label, fontsize=9, fontweight="bold")


def format_table_latex(
    headers: List[str],
    rows: List[List[Any]],
    caption: str = "",
    label: str = "",
) -> str:
    """Generates complete IEEEtran-compatible LaTeX table snippet."""
    aligns = "l" + "c" * (len(headers) - 1)
    escaped_headers = [f"\\textbf{{{escape_latex(h)}}}" for h in headers]
    header_str = " & ".join(escaped_headers) + " \\\\"

    row_strs = []
    for r in rows:
        row_cells = [format_number(c) if isinstance(c, (int, float, np.number)) else escape_latex(str(c)) for c in r]
        row_strs.append(" & ".join(row_cells) + " \\\\")

    tex_lines = [
        "\\begin{table}[htbp]",
        f"\\caption{{{escape_latex(caption)}}}" if caption else "% Table",
        f"\\label{{{label}}}" if label else "",
        "\\centering",
        f"\\begin{{tabular}}{{{aligns}}}",
        "\\hline",
        header_str,
        "\\hline",
    ]
    tex_lines.extend(row_strs)
    tex_lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join([line for line in tex_lines if line])


def format_table_markdown(headers: List[str], rows: List[List[Any]]) -> str:
    """Generates GitHub-Flavored Markdown table."""
    header_str = "| " + " | ".join(headers) + " |"
    sep_str = "| " + " | ".join([":---" if i == 0 else ":---:" for i in range(len(headers))]) + " |"

    row_strs = []
    for r in rows:
        row_cells = [format_number(c) if isinstance(c, (int, float, np.number)) else str(c) for c in r]
        row_strs.append("| " + " | ".join(row_cells) + " |")

    return "\n".join([header_str, sep_str] + row_strs)


def format_table_html(headers: List[str], rows: List[List[Any]], title: str = "") -> str:
    """Generates styled HTML table snippet."""
    th_cells = "".join(f"<th>{h}</th>" for h in headers)
    tr_rows = []

    for r in rows:
        td_cells = "".join(f"<td>{format_number(c) if isinstance(c, (int, float, np.number)) else str(c)}</td>" for c in r)
        tr_rows.append(f"<tr>{td_cells}</tr>")

    title_html = f"<h3>{title}</h3>\n" if title else ""
    table_html = f"<table>\n  <thead><tr>{th_cells}</tr></thead>\n  <tbody>\n    " + "\n    ".join(tr_rows) + "\n  </tbody>\n</table>"
    return title_html + table_html


def format_reference_ieee(
    authors: List[str],
    title: str,
    journal_or_conf: str,
    year: int,
    volume: str = "",
    pages: str = "",
    doi: str = "",
) -> str:
    """Formats a reference string in standard IEEE citation format."""
    auth_str = ", ".join(authors) if authors else "Anon"
    vol_str = f", vol. {volume}" if volume else ""
    page_str = f", pp. {pages}" if pages else ""
    doi_str = f", doi: {doi}." if doi else "."

    return f'{auth_str}, "{title}," \\textit{{{journal_or_conf}}}{vol_str}{page_str}, {year}{doi_str}'


def serialize_publication_data(obj: Any) -> Any:
    """Recursively converts NumPy, PyTorch, and Path objects into JSON-serializable types."""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (Path, os.PathLike)):
        return str(obj)
    elif isinstance(obj, dict):
        return {str(k): serialize_publication_data(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [serialize_publication_data(v) for v in obj]
    elif hasattr(obj, "__dict__"):
        return serialize_publication_data(obj.__dict__)
    return obj
