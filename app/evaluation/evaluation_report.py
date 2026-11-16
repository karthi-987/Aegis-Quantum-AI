"""
Evaluation Report Generator Module for Aegis Quantum AI (Tasks 4.6 + 6.5 - Module 8).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Publication-Ready Evaluation Report Generator:
Generates comprehensive multi-format evaluation report artifacts:
- JSON full telemetry report
- CSV metrics & confusion matrix summary
- Markdown GitHub-Flavored summary
- HTML interactive dashboard summary
- LaTeX publication-ready metric tables for IEEE Transactions
"""

from datetime import datetime, timezone
import json
import os
from typing import Dict, Any, List, Optional
import pandas as pd

from app.evaluation.evaluation_utils import ensure_dir, result_serialization
from app.core.logging import logger


class EvaluationReportGenerator:
    """
    Task 6.5 Multi-Format Publication Evaluation Report Generator.
    """

    @classmethod
    def generate_all_reports(
        cls,
        evaluation_results: Dict[str, Any],
        output_dir: str = "results/evaluation",
    ) -> Dict[str, str]:
        """
        Generates JSON, CSV, Markdown, HTML, and LaTeX evaluation report artifacts.

        Parameters
        ----------
        evaluation_results : Dict[str, Any]
        output_dir : str, default='results/evaluation'

        Returns
        -------
        Dict[str, str]
            Filepath dictionary of generated report artifacts.
        """
        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        report_paths = {
            "evaluation_report_json": os.path.join(output_dir, "evaluation_report.json"),
            "metrics_json": os.path.join(output_dir, "metrics.json"),
            "classification_report_txt": os.path.join(output_dir, "classification_report.txt"),
            "evaluation_summary_csv": os.path.join(output_dir, "evaluation_summary.csv"),
            "evaluation_report_md": os.path.join(output_dir, "evaluation_report.md"),
            "evaluation_report_html": os.path.join(output_dir, "evaluation_report.html"),
            "publication_table_tex": os.path.join(output_dir, "publication_table.tex"),
        }

        clean_results = result_serialization(evaluation_results)
        metrics = clean_results.get("metrics", clean_results)

        # 1. JSON Reports
        with open(report_paths["evaluation_report_json"], "w", encoding="utf-8") as f:
            json.dump(clean_results, f, indent=4)

        with open(report_paths["metrics_json"], "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)

        # 2. CSV Summary
        df = pd.DataFrame([metrics])
        df.to_csv(report_paths["evaluation_summary_csv"], index=False)

        # 3. ASCII Text Report
        cls._write_text_report(metrics, report_paths["classification_report_txt"])

        # 4. Markdown Report
        cls._write_markdown_report(metrics, report_paths["evaluation_report_md"])

        # 5. HTML Report
        cls._write_html_report(metrics, report_paths["evaluation_report_html"])

        # 6. LaTeX Table
        cls._write_latex_table(metrics, report_paths["publication_table_tex"])

        logger.info(f"[EvaluationReportGenerator] Generated multi-format evaluation reports in '{output_dir}'.")
        return report_paths

    @staticmethod
    def _write_text_report(metrics: Dict[str, float], file_path: str) -> None:
        """Writes ASCII metric summary text file."""
        lines = [
            "==========================================================================",
            "          AEGIS QUANTUM AI — EVALUATION SUMMARY REPORT                    ",
            "==========================================================================",
            f"Timestamp : {datetime.now(timezone.utc).isoformat()}",
            "--------------------------------------------------------------------------",
            "PERFORMANCE METRICS:",
        ]
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                lines.append(f"  - {k:<35}: {v:.4f}")
        lines.append("==========================================================================")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    @classmethod
    def _write_markdown_report(cls, metrics: Dict[str, float], file_path: str) -> None:
        """Writes GitHub-Flavored Markdown evaluation report."""
        md_lines = [
            "# Aegis Quantum AI — Evaluation Report",
            "",
            f"**Timestamp**: `{datetime.now(timezone.utc).isoformat()}`",
            "",
            "## Primary Performance Metrics",
            "",
            "| Metric Name | Value |",
            "| :--- | :--- |",
        ]
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                md_lines.append(f"| `{k}` | `{v:.4f}` |")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")

    @classmethod
    def _write_html_report(cls, metrics: Dict[str, float], file_path: str) -> None:
        """Writes styled HTML evaluation report."""
        rows = "".join(f"<tr><td><code>{k}</code></td><td>{v:.4f}</td></tr>" for k, v in metrics.items() if isinstance(v, (int, float)))

        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Aegis Quantum AI — Evaluation Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 40px; }}
        h1 {{ color: #38bdf8; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 20px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
        th, td {{ padding: 12px 16px; text-align: left; border-bottom: 1px solid #334155; }}
        th {{ background: #334155; color: #38bdf8; }}
        code {{ background: #090d16; padding: 2px 6px; border-radius: 4px; color: #a7f3d0; }}
    </style>
</head>
<body>
    <h1>Aegis Quantum AI — Model Evaluation Report</h1>
    <p>Generated at <code>{datetime.now(timezone.utc).isoformat()}</code></p>
    <table>
        <thead><tr><th>Metric Name</th><th>Value</th></tr></thead>
        <tbody>{rows}</tbody>
    </table>
</body>
</html>"""

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html_content)

    @classmethod
    def _write_latex_table(cls, metrics: Dict[str, float], file_path: str) -> None:
        """Writes LaTeX publication-ready metric table for IEEE Transactions."""
        tex_lines = [
            "% IEEE Transactions Publication Metric Table",
            "\\begin{table}[htbp]",
            "\\caption{Performance Evaluation of Aegis Quantum AI Framework}",
            "\\label{tab:evaluation_results}",
            "\\centering",
            "\\begin{tabular}{lc}",
            "\\hline",
            "\\textbf{Evaluation Metric} & \\textbf{Score} \\\\",
            "\\hline",
        ]

        important_keys = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc", "mcc"]
        for k in important_keys:
            if k in metrics:
                label = k.replace("_", " ").title()
                tex_lines.append(f"{label:<30} & {metrics[k]:.4f} \\\\")

        tex_lines.extend([
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
        ])

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(tex_lines) + "\n")
