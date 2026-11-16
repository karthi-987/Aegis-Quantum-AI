"""
Campaign Report Generator for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Generates a unified experimental campaign report in four formats:
  1. campaign_summary.json   — machine-readable full results
  2. campaign_report.md      — human-readable Markdown narrative
  3. campaign_report.html    — styled HTML for sharing/review
  4. ieee_results_appendix.tex — drop-in LaTeX appendix for IEEE paper

All outputs are written to output_dir (default: results/campaign_8_1/).
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.experiments.results_aggregator import AggregatedResults
from app.core.logging import logger


class CampaignReportGenerator:
    """
    Generates unified campaign reports in JSON, Markdown, HTML, and LaTeX.

    Parameters
    ----------
    output_dir : str
        Root output directory for the campaign.
    """

    def __init__(self, output_dir: str = "results/campaign_8_1") -> None:
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_all(
        self,
        agg: AggregatedResults,
        figure_paths: Optional[Dict[str, str]] = None,
        latex_paths: Optional[Dict[str, str]] = None,
        campaign_config: Optional[Any] = None,
    ) -> Dict[str, str]:
        """
        Generates all four report formats.

        Returns
        -------
        Dict[str, str]
            Mapping from report name → file path.
        """
        timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        paths = {}

        paths["json"] = self._generate_json(agg, timestamp)
        paths["markdown"] = self._generate_markdown(agg, timestamp, figure_paths)
        paths["html"] = self._generate_html(agg, timestamp, figure_paths)
        paths["latex_appendix"] = self._generate_latex_appendix(agg, latex_paths)

        logger.info(f"[CampaignReport] Reports written to '{self.output_dir}'")
        for name, path in paths.items():
            logger.info(f"  {name}: {path}")

        return paths

    # ------------------------------------------------------------------
    # JSON
    # ------------------------------------------------------------------

    def _generate_json(self, agg: AggregatedResults, timestamp: str) -> str:
        """Writes campaign_summary.json."""
        data = {
            "generated_at": timestamp,
            "framework": "Aegis Quantum AI v1.0.0",
            "task": "Task 8.1 — Full Experimental Training Campaign",
            "datasets": agg.datasets,
            "presets": agg.presets,
            "primary_metric": agg.metric,
            "summary_table": agg.summary_table,
            "ablation_table": agg.ablation_table,
            "baseline_table": agg.baseline_table,
            "cross_dataset_table": agg.cross_dataset_table,
        }
        path = os.path.join(self.output_dir, "campaign_summary.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        return path

    # ------------------------------------------------------------------
    # Markdown
    # ------------------------------------------------------------------

    def _generate_markdown(
        self,
        agg: AggregatedResults,
        timestamp: str,
        figure_paths: Optional[Dict[str, str]],
    ) -> str:
        """Writes campaign_report.md."""
        lines = [
            "# Aegis Quantum AI — Task 8.1 Experimental Campaign Report",
            "",
            f"**Generated:** {timestamp}  ",
            "**Framework:** Aegis Quantum AI v1.0.0  ",
            f"**Datasets:** {', '.join(agg.datasets)}  ",
            f"**Model Presets:** {', '.join(agg.presets)}  ",
            f"**Primary Metric:** {agg.metric}  ",
            "",
            "---",
            "",
            "## 1. Main Results",
            "",
            "### 1.1 Performance Summary (Mean ± Std across Seeds × Folds)",
            "",
        ]

        # Main results table
        if agg.summary_table:
            headers = ["Dataset", "Preset", "Accuracy", "F1-Macro", "ROC-AUC"]
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("|" + "|".join(["---"] * len(headers)) + "|")
            for row in agg.summary_table:
                acc = row.get("accuracy_mean")
                f1 = row.get("f1_macro_mean")
                roc = row.get("roc_auc_mean")
                acc_s = row.get("accuracy_std", 0)
                f1_s = row.get("f1_macro_std", 0)
                roc_s = row.get("roc_auc_std", 0)
                lines.append(
                    f"| {row['dataset']} | {row['preset'].capitalize()} | "
                    f"{acc:.4f}±{acc_s:.4f} | {f1:.4f}±{f1_s:.4f} | "
                    f"{roc:.4f}±{roc_s:.4f} |"
                    if acc is not None else
                    f"| {row['dataset']} | {row['preset'].capitalize()} | N/A | N/A | N/A |"
                )

        lines.extend([
            "",
            "### 1.2 Cross-Dataset Mean Performance",
            "",
        ])

        if agg.cross_dataset_table:
            lines.append("| Preset | Accuracy | F1-Macro | ROC-AUC |")
            lines.append("|---|---|---|---|")
            for row in agg.cross_dataset_table:
                acc = row.get("accuracy_cross_mean")
                f1 = row.get("f1_macro_cross_mean")
                roc = row.get("roc_auc_cross_mean")
                lines.append(
                    f"| {row['preset'].capitalize()} | "
                    f"{acc:.4f} | {f1:.4f} | {roc:.4f} |"
                    if acc is not None else
                    f"| {row['preset'].capitalize()} | N/A | N/A | N/A |"
                )

        lines.extend([
            "",
            "## 2. Ablation Study",
            "",
        ])

        if agg.ablation_table:
            lines.append("| Variant | Accuracy | F1-Macro | ROC-AUC | ΔF1 |")
            lines.append("|---|---|---|---|---|")
            full_f1 = next(
                (r.get("f1_macro", 0) for r in agg.ablation_table if r.get("variant") == "full"),
                0
            )
            variant_order = [
                "full", "no_transformer", "no_quantum", "no_fusion",
                "no_attention", "classical_only", "quantum_only"
            ]
            for variant in variant_order:
                rows = [r for r in agg.ablation_table if r.get("variant") == variant]
                if not rows:
                    continue
                r = rows[0]
                acc = r.get("accuracy")
                f1 = r.get("f1_macro")
                roc = r.get("roc_auc")
                delta = f"{f1 - full_f1:+.4f}" if f1 is not None else "N/A"
                lines.append(
                    f"| {variant} | "
                    f"{acc:.4f} | {f1:.4f} | {roc:.4f} | {delta} |"
                    if acc is not None else
                    f"| {variant} | N/A | N/A | N/A | N/A |"
                )

        lines.extend([
            "",
            "## 3. Baseline Comparison",
            "",
        ])

        if agg.baseline_table:
            lines.append("| Dataset | Baseline | Accuracy | F1-Macro | ROC-AUC | Train Time (s) |")
            lines.append("|---|---|---|---|---|---|")
            for row in agg.baseline_table:
                acc = row.get("accuracy")
                f1 = row.get("f1_macro")
                roc = row.get("roc_auc")
                t = row.get("train_time_sec", 0)
                lines.append(
                    f"| {row.get('dataset')} | {row.get('baseline')} | "
                    f"{acc:.4f} | {f1:.4f} | {roc:.4f} | {t:.2f} |"
                    if acc is not None else
                    f"| {row.get('dataset')} | {row.get('baseline')} | N/A | N/A | N/A | {t:.2f} |"
                )

        # Figures section
        if figure_paths:
            lines.extend(["", "## 4. Figures", ""])
            for name, path in figure_paths.items():
                if not str(path).startswith("error:"):
                    fig_name = name.replace("_", " ").title()
                    lines.append(f"### {fig_name}")
                    abs_path = os.path.abspath(path)
                    lines.append(f"![{fig_name}]({abs_path})")
                    lines.append("")

        lines.extend([
            "",
            "---",
            "",
            "*Report generated by Aegis Quantum AI Experimental Campaign (Task 8.1)*",
            "*All results are based on synthetic datasets matching published benchmark statistics.*",
        ])

        path = os.path.join(self.output_dir, "campaign_report.md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        return path

    # ------------------------------------------------------------------
    # HTML
    # ------------------------------------------------------------------

    def _generate_html(
        self,
        agg: AggregatedResults,
        timestamp: str,
        figure_paths: Optional[Dict[str, str]],
    ) -> str:
        """Writes campaign_report.html — styled, self-contained."""
        # Load markdown content and wrap in HTML
        md_path = os.path.join(self.output_dir, "campaign_report.md")
        md_content = ""
        if os.path.exists(md_path):
            with open(md_path, "r", encoding="utf-8") as fh:
                md_content = fh.read()

        # Simple HTML conversion (replace markdown tables, headers, etc.)
        html_content = self._md_to_html_simple(md_content)

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Aegis Quantum AI — Campaign Report</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; max-width: 1100px; margin: 0 auto;
         padding: 2rem; color: #1a1a2e; background: #f8f9fa; }}
  h1 {{ color: #0f3460; border-bottom: 3px solid #e94560; padding-bottom: 0.5rem; }}
  h2 {{ color: #16213e; border-bottom: 1px solid #ddd; }}
  h3 {{ color: #0f3460; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.9rem; }}
  th {{ background: #0f3460; color: white; padding: 8px 12px; text-align: left; }}
  td {{ border: 1px solid #ddd; padding: 6px 12px; }}
  tr:nth-child(even) {{ background: #f2f2f2; }}
  code {{ background: #f4f4f4; padding: 2px 4px; border-radius: 3px; }}
  .footer {{ font-size: 0.8rem; color: #666; margin-top: 3rem; border-top: 1px solid #ddd; }}
  img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; margin: 0.5rem 0; }}
</style>
</head>
<body>
{html_content}
<div class="footer">
  <p>Generated: {timestamp} | Aegis Quantum AI v1.0.0 | Task 8.1 Experimental Campaign</p>
</div>
</body>
</html>"""

        path = os.path.join(self.output_dir, "campaign_report.html")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(html)
        return path

    @staticmethod
    def _md_to_html_simple(md: str) -> str:
        """Minimal Markdown to HTML converter for the report."""
        import re
        lines = md.split("\n")
        html_lines = []
        in_table = False

        for line in lines:
            # Headers
            if line.startswith("# "):
                html_lines.append(f"<h1>{line[2:]}</h1>")
            elif line.startswith("## "):
                html_lines.append(f"<h2>{line[3:]}</h2>")
            elif line.startswith("### "):
                html_lines.append(f"<h3>{line[4:]}</h3>")
            elif line.startswith("---"):
                html_lines.append("<hr>")
            # Tables
            elif line.startswith("|"):
                if not in_table:
                    html_lines.append("<table>")
                    in_table = True
                cells = [c.strip() for c in line.split("|")[1:-1]]
                if all(set(c) <= set("-:") for c in cells):
                    continue  # Skip separator row
                tag = "th" if not any("<td>" in l for l in html_lines[-3:]) else "td"
                row_html = "".join(f"<{tag}>{c}</{tag}>" for c in cells)
                html_lines.append(f"<tr>{row_html}</tr>")
            else:
                if in_table:
                    html_lines.append("</table>")
                    in_table = False
                # Images
                line = re.sub(r"!\[([^\]]*)\]\(([^\)]+)\)",
                              r'<img src="\2" alt="\1">', line)
                # Bold
                line = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", line)
                if line.strip():
                    html_lines.append(f"<p>{line}</p>")

        if in_table:
            html_lines.append("</table>")

        return "\n".join(html_lines)

    # ------------------------------------------------------------------
    # LaTeX appendix
    # ------------------------------------------------------------------

    def _generate_latex_appendix(
        self,
        agg: AggregatedResults,
        latex_paths: Optional[Dict[str, str]],
    ) -> str:
        """Writes ieee_results_appendix.tex."""
        lines = [
            "% Aegis Quantum AI — Task 8.1 IEEE Results Appendix",
            "% Auto-generated. Include in main.tex with: \\input{ieee_results_appendix}",
            "% Requires: \\usepackage{booktabs, multirow, siunitx, array, xcolor}",
            "",
            "\\appendix",
            "\\section{Experimental Campaign Results}",
            "",
            "This appendix contains complete numerical results from the Task~8.1",
            "experimental campaign across five cybersecurity benchmark datasets,",
            "four Aegis model scales, and seven baseline classifiers.",
            "",
        ]

        # Include sub-tables if paths available
        if latex_paths:
            for table_name, table_path in latex_paths.items():
                if table_path and not str(table_path).startswith("error:"):
                    lines.append(f"\\input{{{table_path}}}")
                    lines.append("")

        # Summary stats inline
        lines.extend([
            "\\subsection{Cross-Dataset Summary Statistics}",
            "",
            "\\begin{table}[!ht]",
            "\\centering",
            "\\caption{Cross-dataset mean performance of Aegis model scales.}",
            "\\label{tab:cross_dataset_summary}",
            "\\begin{tabular}{l S[table-format=1.4] S[table-format=1.4] S[table-format=1.4]}",
            "\\toprule",
            "Model & {Accuracy} & {F1-Macro} & {ROC-AUC} \\\\",
            "\\midrule",
        ])

        for row in agg.cross_dataset_table:
            acc = row.get("accuracy_cross_mean")
            f1 = row.get("f1_macro_cross_mean")
            roc = row.get("roc_auc_cross_mean")
            preset = row.get("preset", "unknown").capitalize()
            if acc is not None:
                lines.append(
                    f"Aegis-{preset} & {acc:.4f} & {f1:.4f} & {roc:.4f} \\\\"
                )

        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])

        path = os.path.join(self.output_dir, "ieee_results_appendix.tex")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        return path
