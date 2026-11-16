"""
LIME Report Generator Module for Aegis Quantum AI (Task 7.3).

Defines LIMEReportGenerator for exporting multi-format reporting artifacts:
JSON, CSV, Markdown, HTML, and LaTeX-ready tables.
"""

import json
import os
from typing import Dict, Any, List, Optional, Union

from app.explainability.explanation_result import ExplanationResult
from app.explainability.lime.lime_config import LIMEConfig
from app.explainability.lime.lime_statistics import LIMEStatistics


class LIMEReportGenerator:
    """
    Report Export Manager for LIME Explanations.
    """

    @classmethod
    def generate_all_reports(
        cls,
        result: ExplanationResult,
        stats_dict: Optional[Dict[str, Any]] = None,
        config: Optional[LIMEConfig] = None,
        output_dir: str = "results/lime",
    ) -> Dict[str, str]:
        """
        Generates and writes JSON, CSV, Markdown, HTML, and LaTeX report files.

        Parameters
        ----------
        result : ExplanationResult
        stats_dict : Optional[Dict[str, Any]]
        config : Optional[LIMEConfig]
        output_dir : str, default='results/lime'

        Returns
        -------
        Dict[str, str]
            Map of report format to file path.
        """
        os.makedirs(output_dir, exist_ok=True)
        stats = stats_dict or LIMEStatistics.compute_lime_statistics(result.feature_importance)
        cfg = config or LIMEConfig()

        json_path = os.path.join(output_dir, "lime_report.json")
        csv_path = os.path.join(output_dir, "lime_importance.csv")
        md_path = os.path.join(output_dir, "lime_report.md")
        html_path = os.path.join(output_dir, "lime_report.html")
        tex_path = os.path.join(output_dir, "lime_table.tex")

        cls.export_json(result, stats, cfg, json_path)
        cls.export_csv(result, csv_path)
        cls.export_markdown(result, stats, cfg, md_path)
        cls.export_html(result, stats, cfg, html_path)
        cls.export_latex(result, tex_path)

        return {
            "lime_report_json": json_path,
            "lime_importance_csv": csv_path,
            "lime_report_md": md_path,
            "lime_report_html": html_path,
            "lime_table_tex": tex_path,
        }

    @classmethod
    def export_json(cls, result: ExplanationResult, stats: Dict[str, Any], config: LIMEConfig, file_path: str) -> str:
        """Exports JSON report."""
        report_data = {
            "explanation_result": result.to_dict(),
            "statistics": stats,
            "config": config.to_dict(),
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)
        return file_path

    @classmethod
    def export_csv(cls, result: ExplanationResult, file_path: str) -> str:
        """Exports CSV feature attributions report."""
        return result.to_csv(file_path)

    @classmethod
    def export_markdown(cls, result: ExplanationResult, stats: Dict[str, Any], config: LIMEConfig, file_path: str) -> str:
        """Exports Markdown report."""
        r2 = stats.get("local_r2_fidelity", result.metadata.get("r2_score", 1.0))
        lines = [
            f"# LIME Explanation Report",
            "",
            f"- **Sampling Strategy**: `{config.sampling_strategy}`",
            f"- **Neighborhood Size**: `{config.neighborhood_size}`",
            f"- **Local R^2 Fidelity**: `{r2:.4f}`",
            f"- **Execution Time**: `{result.execution_time:.4f} seconds`",
            f"- **Confidence**: `{result.confidence:.4f}`",
            f"- **Predicted Class**: `{result.class_label}`",
            f"- **Experiment ID**: `{result.experiment_id or 'N/A'}`",
            f"- **Model Version**: `{result.model_version or 'v1.0'}`",
            "",
            "## Statistical Summary",
            "",
            f"- **Sparsity**: `{stats.get('sparsity', 0.0):.4f}`",
            f"- **Attribution Entropy**: `{stats.get('entropy', 0.0):.4f}`",
            f"- **Feature Stability**: `{stats.get('overall_feature_stability', 1.0):.4f}`",
            "",
            "## Top Feature Attributions",
            "",
            "| Rank | Feature Name | LIME Coefficient Weight | Normalized Impact |",
            "|------|--------------|-------------------------|-------------------|",
        ]

        top_feats = result.top_features[: config.top_k_features]
        for rank, (feat, score) in enumerate(top_feats, 1):
            norm = result.normalized_importance.get(feat, 0.0) if isinstance(result.normalized_importance, dict) else 0.0
            lines.append(f"| {rank} | `{feat}` | {score:.6f} | {norm:.6f} |")

        md_str = "\n".join(lines)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(md_str)
        return md_str

    @classmethod
    def export_html(cls, result: ExplanationResult, stats: Dict[str, Any], config: LIMEConfig, file_path: str) -> str:
        """Exports HTML webpage summary report."""
        r2 = stats.get("local_r2_fidelity", result.metadata.get("r2_score", 1.0))
        lines = [
            "<!DOCTYPE html>",
            "<html><head><meta charset='utf-8'><title>LIME Explanation Report</title>",
            "<style>",
            "body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 40px; background: #f8f9fa; }",
            "h1 { color: #2ca02c; } table { border-collapse: collapse; width: 100%; background: white; }",
            "th, td { padding: 10px; border-bottom: 1px solid #ddd; text-align: left; } th { background: #2ca02c; color: white; }",
            "</style></head><body>",
            f"<h1>LIME Explanation Report ({config.sampling_strategy})</h1>",
            f"<p><strong>Confidence:</strong> {result.confidence:.4f} | <strong>Local R^2 Fidelity:</strong> {r2:.4f} | <strong>Execution Time:</strong> {result.execution_time:.4f}s</p>",
            "<table><thead><tr><th>Rank</th><th>Feature</th><th>Coefficient Weight</th></tr></thead><tbody>",
        ]

        for rank, (feat, score) in enumerate(result.top_features[: config.top_k_features], 1):
            lines.append(f"<tr><td>{rank}</td><td><code>{feat}</code></td><td>{score:.6f}</td></tr>")

        lines.extend(["</tbody></table></body></html>"])
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return file_path

    @classmethod
    def export_latex(cls, result: ExplanationResult, file_path: str, top_k: int = 10) -> str:
        """Exports publication-ready LaTeX table snippet."""
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{LIME Local Surrogate Coefficients for Aegis Hybrid Model}",
            "\\label{tab:lime_coefficients}",
            "\\begin{tabular}{cccc}",
            "\\hline",
            "\\textbf{Rank} & \\textbf{Feature} & \\textbf{LIME Coefficient} & \\textbf{Normalized Score} \\\\",
            "\\hline",
        ]

        top_feats = result.top_features[:top_k]
        for rank, (feat, score) in enumerate(top_feats, 1):
            norm = result.normalized_importance.get(feat, 0.0) if isinstance(result.normalized_importance, dict) else 0.0
            safe_feat = feat.replace("_", "\\_")
            lines.append(f"{rank} & \\texttt{{{safe_feat}}} & {score:.6f} & {norm:.6f} \\\\")

        lines.extend([
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
        ])

        tex_str = "\n".join(lines)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(tex_str)
        return file_path
