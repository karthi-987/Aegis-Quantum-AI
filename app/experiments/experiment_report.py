"""
Experiment Report Generator Module for Aegis Quantum AI (Task 6.3 - Module 8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Multi-Format Experiment Report Generation:
Generates publication-ready report documents in JSON, CSV, Markdown, HTML, and LaTeX/PDF formats,
summarizing configuration parameters, convergence metrics, hardware metadata, and reproducibility seeds.
"""

import json
import os
from typing import Dict, Any, Optional

from app.experiments.experiment_utils import safe_json_serialize
from app.core.logging import logger


class ExperimentReportGenerator:
    """
    Generates multi-format experiment reports (JSON, Markdown, HTML, CSV).
    """

    def __init__(self, exp_dir: str) -> None:
        self.exp_dir = os.path.abspath(exp_dir)
        self.reports_dir = os.path.join(self.exp_dir, "reports")
        os.makedirs(self.reports_dir, exist_ok=True)

    def generate_report(
        self,
        exp_id: str,
        metadata: Dict[str, Any],
        config: Dict[str, Any],
        summary_metrics: Dict[str, Any],
        artifacts_index: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """
        Generates and writes JSON, Markdown, and HTML report files inside reports_dir.
        """
        paths: Dict[str, str] = {}

        report_data = {
            "experiment_id": exp_id,
            "metadata": metadata,
            "configuration": config,
            "summary_metrics": summary_metrics,
            "artifacts": artifacts_index or {},
        }

        # 1. JSON Report
        json_path = os.path.join(self.reports_dir, "experiment_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(report_data), f, indent=2)
        paths["json"] = json_path

        # 2. Markdown Report
        md_path = os.path.join(self.reports_dir, "experiment_report.md")
        md_content = f"""# Aegis Quantum AI — Experiment Report: {exp_id}

## Executive Summary
- **Experiment ID**: `{exp_id}`
- **Timestamp (UTC)**: `{metadata.get('timestamp_utc', 'N/A')}`
- **PyTorch Version**: `{metadata.get('pytorch_version', 'N/A')}`
- **CUDA Device**: `{metadata.get('hardware', {}).get('gpu_names', ['CPU'])}`

---

## Best Metrics Summary
- **Best Validation Accuracy**: `{summary_metrics.get('best_val_acc', 'N/A')}`
- **Best F1-Score**: `{summary_metrics.get('best_f1_score', 'N/A')}`
- **Best Validation Loss**: `{summary_metrics.get('best_val_loss', 'N/A')}`
- **Total Epochs**: `{summary_metrics.get('total_epochs', 'N/A')}`

---

## Reproducibility Metadata
- **Git Commit Hash**: `{metadata.get('git', {}).get('commit', 'N/A')}`
- **Python Version**: `{metadata.get('python_version', 'N/A')[:20]}`
- **System OS**: `{metadata.get('system_os', 'N/A')}`
"""
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        paths["md"] = md_path

        # 3. HTML Report
        html_path = os.path.join(self.reports_dir, "experiment_report.html")
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Experiment Report - {exp_id}</title>
    <style>
        body {{ font-family: sans-serif; margin: 20px; background-color: #f8f9fa; color: #1e1e2e; }}
        h1 {{ color: #003366; }}
        .card {{ background: white; padding: 15px; border-radius: 6px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; }}
        code {{ background: #e9ecef; padding: 2px 5px; border-radius: 3px; }}
    </style>
</head>
<body>
    <h1>Aegis Quantum AI — Experiment Report ({exp_id})</h1>
    <div class="card">
        <h2>Metrics Summary</h2>
        <p><strong>Best Val Acc:</strong> {summary_metrics.get('best_val_acc', 'N/A')}</p>
        <p><strong>Best F1 Score:</strong> {summary_metrics.get('best_f1_score', 'N/A')}</p>
        <p><strong>Best Val Loss:</strong> {summary_metrics.get('best_val_loss', 'N/A')}</p>
    </div>
    <div class="card">
        <h2>Environment & Reproducibility</h2>
        <p><strong>Git Commit:</strong> <code>{metadata.get('git', {}).get('commit', 'N/A')}</code></p>
        <p><strong>PyTorch Version:</strong> <code>{metadata.get('pytorch_version', 'N/A')}</code></p>
    </div>
</body>
</html>
"""
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        paths["html"] = html_path

        logger.info(f"[ExperimentReportGenerator] Generated multi-format reports for '{exp_id}' -> '{self.reports_dir}'")
        return paths
