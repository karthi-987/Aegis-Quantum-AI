"""
Experiment Exporter Module for Aegis Quantum AI (Task 6.7 - Module 9).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Exports complete experiment research records across JSON, CSV, Markdown, YAML, HTML, and ZIP formats.
"""

import os
import json
import yaml
from typing import Dict, Any, List, Optional

from app.research.research_utils import (
    safe_write_file,
    safe_write_json,
    safe_write_yaml,
    ensure_dir,
    format_number,
    archive_directory_to_zip,
)
from app.research.experiment_registry import ExperimentRecord


class ExperimentExporter:
    """
    Multi-format Research Experiment Exporter.
    """

    @classmethod
    def export_to_json(cls, record_dict: Dict[str, Any], output_path: str) -> str:
        """Exports experiment record to JSON file."""
        return safe_write_json(record_dict, output_path)

    @classmethod
    def export_to_yaml(cls, record_dict: Dict[str, Any], output_path: str) -> str:
        """Exports experiment record to YAML file."""
        return safe_write_yaml(record_dict, output_path)

    @classmethod
    def export_to_markdown(cls, record_dict: Dict[str, Any], output_path: str) -> str:
        """Exports experiment summary report to Markdown file."""
        exp_id = record_dict.get("experiment_id", "EXP_0000")
        name = record_dict.get("name", "Experiment")
        status = record_dict.get("status", "N/A")
        metrics = record_dict.get("metrics", {})

        lines = [
            f"# Experiment Report — {exp_id}",
            f"- **Name**: {name}",
            f"- **Status**: {status}",
            f"- **Model Version**: {record_dict.get('model_version', 'v1.0.0')}",
            f"- **Date**: {record_dict.get('date', 'N/A')}",
            "\n## Metrics Summary",
        ]

        if metrics:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    lines.append(f"- **{k}**: {v:.4f}")

        md_content = "\n".join(lines)
        return safe_write_file(md_content, output_path)

    @classmethod
    def export_to_csv(cls, record_dict: Dict[str, Any], output_path: str) -> str:
        """Exports experiment summary to CSV file."""
        metrics = record_dict.get("metrics", {})
        headers = ["experiment_id", "name", "status", "model_version"] + list(metrics.keys())
        values = [
            str(record_dict.get("experiment_id")),
            str(record_dict.get("name")),
            str(record_dict.get("status")),
            str(record_dict.get("model_version")),
        ] + [str(v) for v in metrics.values()]

        csv_str = ",".join(headers) + "\n" + ",".join(values)
        return safe_write_file(csv_str, output_path)

    @classmethod
    def export_to_html(cls, record_dict: Dict[str, Any], output_path: str) -> str:
        """Exports HTML format report."""
        exp_id = record_dict.get("experiment_id", "EXP_0000")
        name = record_dict.get("name", "Experiment")
        metrics = record_dict.get("metrics", {})

        m_rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in metrics.items())
        html = f"""<!DOCTYPE html>
<html>
<head><title>Experiment {exp_id}</title></head>
<body>
  <h1>Experiment Report — {exp_id} ({name})</h1>
  <h3>Metrics</h3>
  <table border="1">
    <tr><th>Metric</th><th>Value</th></tr>
    {m_rows}
  </table>
</body>
</html>"""
        return safe_write_file(html, output_path)

    @classmethod
    def export_to_zip_package(cls, experiment_dir: str, zip_output_path: str) -> str:
        """Exports experiment directory into ZIP package."""
        return archive_directory_to_zip(experiment_dir, zip_output_path)
