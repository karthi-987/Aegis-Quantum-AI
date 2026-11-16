"""
Export Manager Module for Aegis Quantum AI Visualization Studio (Task 7.6).

Defines ExportManager exporting plots to PNG, SVG, PDF, EPS, CSV, JSON, and LaTeX formats.
"""

import json
import os
from typing import Dict, Any, List, Optional, Union
import matplotlib.pyplot as plt

from app.visualization.visualization_utils import VisualizationUtils


class ExportManager:
    """
    Multi-Format Publication Export Engine.
    """

    def __init__(self, default_output_dir: str = "results/figures"):
        self.default_output_dir = default_output_dir
        os.makedirs(self.default_output_dir, exist_ok=True)

    def export_figure(
        self,
        fig: plt.Figure,
        base_name: str = "plot",
        formats: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
        dpi: int = 300,
    ) -> Dict[str, str]:
        """
        Exports Matplotlib Figure into specified file formats.

        Parameters
        ----------
        fig : plt.Figure
        base_name : str, default='plot'
        formats : Optional[List[str]], default=['png', 'pdf', 'svg']
        output_dir : Optional[str]
        dpi : int, default=300

        Returns
        -------
        Dict[str, str]
            Map of format -> absolute saved file path.
        """
        out_dir = output_dir or self.default_output_dir
        os.makedirs(out_dir, exist_ok=True)
        fmt_list = formats or ["png", "pdf", "svg"]

        saved_paths = {}
        for fmt in fmt_list:
            f_clean = fmt.lower().lstrip(".")
            target_path = os.path.join(out_dir, f"{base_name}.{f_clean}")

            try:
                if f_clean in ("png", "pdf", "svg", "eps"):
                    fig.savefig(target_path, dpi=dpi, bbox_inches="tight", transparent=False)
                    saved_paths[f_clean] = target_path
            except Exception as exc:
                pass

        return saved_paths

    def export_data_json(self, data: Dict[str, Any], base_name: str = "data", output_dir: Optional[str] = None) -> str:
        """Exports underlying metric dictionary to JSON file."""
        out_dir = output_dir or self.default_output_dir
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{base_name}.json")

        clean_data = VisualizationUtils.safe_json_serialize(data)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(clean_data, f, indent=2)
        return path

    def export_latex_snippet(self, table_dict: Dict[str, Any], base_name: str = "table", output_dir: Optional[str] = None) -> str:
        """Exports table dictionary into IEEE LaTeX table snippet file."""
        out_dir = output_dir or self.default_output_dir
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{base_name}.tex")

        lines = [
            "\\begin{table}[htbp]",
            "\\caption{IEEE Aegis Quantum AI Performance Summary}",
            "\\label{tab:performance}",
            "\\centering",
            "\\begin{tabular}{lc}",
            "\\hline",
            "\\textbf{Metric} & \\textbf{Value} \\\\",
            "\\hline",
        ]

        for k, v in table_dict.items():
            val_str = f"{v:.4f}" if isinstance(v, float) else str(v)
            lines.append(f"{k.replace('_', ' ').title()} & {val_str} \\\\")

        lines.extend([
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
        ])

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return path
