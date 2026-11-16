"""
Report Generator Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Publication-Ready Benchmark Reporting:
Automatically aggregating all profiling results into standardised report
formats ensures:

  1. Reproducibility — any researcher can re-run the benchmark suite and
     compare against the published reports.
  2. Accessibility — HTML reports are viewable without code; CSV reports
     import directly into LaTeX or spreadsheet tools for publication tables;
     Markdown reports embed cleanly in README files and GitHub Pages.
  3. Archivability — JSON reports serve as the machine-readable ground-truth
     that downstream tooling (dashboards, MLflow, W&B) can ingest.

Supported output formats
------------------------
- JSON   — Machine-readable, supports nested structures.
- CSV    — Flat table; one row per benchmark.
- Markdown — GitHub/LaTeX-compatible ASCII table.
- HTML  — Self-contained, no external CSS dependencies.
"""

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.benchmark.benchmark_utils import format_benchmark_table, export_to_csv_string
from app.core.logging import logger


class ReportGenerator:
    """
    Multi-Format Benchmark Report Generator.

    Collects benchmark results from any combination of profilers and exports
    them in JSON, CSV, Markdown, and HTML formats.

    Parameters
    ----------
    output_dir : str
        Directory where all report files are written.
    report_name : str, default='benchmark_report'
        Base filename (without extension) for all report files.

    Examples
    --------
    >>> gen = ReportGenerator(output_dir="results/benchmarks")
    >>> gen.add_section("latency", latency_result.to_dict())
    >>> gen.add_section("memory", memory_result.to_dict())
    >>> paths = gen.generate_all()
    """

    def __init__(
        self,
        output_dir: str,
        report_name: str = "benchmark_report",
    ) -> None:
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.report_name = report_name
        self._sections: Dict[str, Any] = {}
        self._generated_at: str = datetime.now(timezone.utc).isoformat()

    def add_section(self, section_name: str, data: Any) -> None:
        """
        Add a named data section to the report.

        Parameters
        ----------
        section_name : str
            Logical name for this benchmark section (e.g. ``'latency'``).
        data : Any
            JSON-serialisable data (dict, list, scalar, etc.).
        """
        self._sections[section_name] = data
        logger.debug(f"[ReportGenerator] Added section '{section_name}'.")

    def add_sections(self, sections: Dict[str, Any]) -> None:
        """
        Add multiple sections at once.

        Parameters
        ----------
        sections : Dict[str, Any]
            Mapping of section name → data.
        """
        for name, data in sections.items():
            self.add_section(name, data)

    # ── Format-specific generators ───────────────────────────────────────────

    def generate_json(self) -> str:
        """
        Write a JSON benchmark report.

        Returns
        -------
        str
            Absolute path to the generated JSON file.
        """
        report_data = {
            "report_name": self.report_name,
            "generated_at": self._generated_at,
            "sections": self._sections,
        }
        path = os.path.join(self.output_dir, f"{self.report_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, default=str)
        logger.info(f"[ReportGenerator] JSON report → {path}")
        return path

    def generate_csv(self) -> str:
        """
        Write a flat CSV benchmark report.

        Each section that contains a dict is flattened as one row with a
        ``section`` column prefix.  Nested dicts are JSON-stringified.

        Returns
        -------
        str
            Absolute path to the generated CSV file.
        """
        rows: List[Dict[str, Any]] = []

        for section_name, data in self._sections.items():
            if isinstance(data, dict):
                flat: Dict[str, Any] = {"section": section_name}
                for k, v in data.items():
                    flat[k] = json.dumps(v, default=str) if isinstance(v, (dict, list)) else v
                rows.append(flat)
            elif isinstance(data, list):
                for i, item in enumerate(data):
                    if isinstance(item, dict):
                        flat = {"section": section_name, "index": i}
                        for k, v in item.items():
                            flat[k] = json.dumps(v, default=str) if isinstance(v, (dict, list)) else v
                        rows.append(flat)

        path = os.path.join(self.output_dir, f"{self.report_name}.csv")
        if rows:
            # Collect all fieldnames
            fieldnames: List[str] = []
            seen = set()
            for row in rows:
                for k in row:
                    if k not in seen:
                        fieldnames.append(k)
                        seen.add(k)

            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in fieldnames})
        else:
            # Write empty file with header
            with open(path, "w", encoding="utf-8") as f:
                f.write("section\n")

        logger.info(f"[ReportGenerator] CSV report → {path}")
        return path

    def generate_markdown(self) -> str:
        """
        Write a Markdown benchmark report.

        Returns
        -------
        str
            Absolute path to the generated Markdown file.
        """
        lines = [
            f"# Benchmark Report: {self.report_name}",
            f"",
            f"**Generated at:** {self._generated_at}",
            f"",
        ]

        for section_name, data in self._sections.items():
            lines.append(f"## {section_name.replace('_', ' ').title()}")
            lines.append("")
            if isinstance(data, dict):
                # Key-value table
                lines.append("| Metric | Value |")
                lines.append("|--------|-------|")
                for k, v in data.items():
                    val_str = json.dumps(v, default=str) if isinstance(v, (dict, list)) else str(v)
                    lines.append(f"| `{k}` | {val_str} |")
            elif isinstance(data, list) and data and isinstance(data[0], dict):
                cols = list(data[0].keys())
                header = "| " + " | ".join(cols) + " |"
                sep = "|-" + "-|-".join(["-" * max(len(c), 4) for c in cols]) + "-|"
                lines.append(header)
                lines.append(sep)
                for row in data:
                    lines.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
            else:
                lines.append(f"```\n{json.dumps(data, indent=2, default=str)}\n```")
            lines.append("")

        path = os.path.join(self.output_dir, f"{self.report_name}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        logger.info(f"[ReportGenerator] Markdown report → {path}")
        return path

    def generate_html(self) -> str:
        """
        Write a self-contained HTML benchmark report.

        Returns
        -------
        str
            Absolute path to the generated HTML file.
        """
        section_html = ""
        for section_name, data in self._sections.items():
            section_title = section_name.replace("_", " ").title()
            section_html += f"<h2>{section_title}</h2>\n"

            if isinstance(data, dict):
                section_html += "<table>\n<tr><th>Metric</th><th>Value</th></tr>\n"
                for k, v in data.items():
                    val_str = json.dumps(v, default=str) if isinstance(v, (dict, list)) else str(v)
                    section_html += f"<tr><td><code>{k}</code></td><td>{val_str}</td></tr>\n"
                section_html += "</table>\n"
            elif isinstance(data, list) and data and isinstance(data[0], dict):
                cols = list(data[0].keys())
                section_html += "<table>\n<tr>"
                section_html += "".join(f"<th>{c}</th>" for c in cols) + "</tr>\n"
                for row in data:
                    section_html += "<tr>"
                    section_html += "".join(f"<td>{row.get(c, '')}</td>" for c in cols)
                    section_html += "</tr>\n"
                section_html += "</table>\n"
            else:
                section_html += f"<pre>{json.dumps(data, indent=2, default=str)}</pre>\n"

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Benchmark Report: {self.report_name}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; background: #f8f9fa; color: #212529; }}
  h1 {{ color: #0d6efd; border-bottom: 2px solid #0d6efd; padding-bottom: 8px; }}
  h2 {{ color: #495057; margin-top: 32px; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.12); }}
  th {{ background: #0d6efd; color: #fff; padding: 10px 14px; text-align: left; }}
  td {{ padding: 8px 14px; border-bottom: 1px solid #dee2e6; }}
  tr:hover {{ background: #e9ecef; }}
  code {{ background: #e9ecef; padding: 2px 6px; border-radius: 4px; }}
  pre {{ background: #212529; color: #f8f9fa; padding: 16px; border-radius: 8px; overflow-x: auto; }}
  .meta {{ color: #6c757d; font-size: 0.9em; margin-bottom: 24px; }}
</style>
</head>
<body>
<h1>🔬 Benchmark Report: {self.report_name}</h1>
<p class="meta">Generated at: {self._generated_at}</p>
{section_html}
</body>
</html>"""

        path = os.path.join(self.output_dir, f"{self.report_name}.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"[ReportGenerator] HTML report → {path}")
        return path

    # ── Master generator ─────────────────────────────────────────────────────

    def generate_all(self) -> Dict[str, str]:
        """
        Generate all four report formats (JSON, CSV, Markdown, HTML).

        Returns
        -------
        Dict[str, str]
            Mapping from format name → file path.
        """
        paths = {
            "json": self.generate_json(),
            "csv": self.generate_csv(),
            "markdown": self.generate_markdown(),
            "html": self.generate_html(),
        }
        logger.info(
            f"[ReportGenerator] Generated {len(paths)} reports in '{self.output_dir}'."
        )
        return paths
