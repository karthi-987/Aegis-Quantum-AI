"""
Explanation Serializer Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationSerializer supporting export to JSON, CSV, Markdown, HTML, YAML,
Pretty JSON, and Compressed JSON (.json.gz), plus import from JSON, YAML, and Dictionary.
"""

import gzip
import json
import os
from typing import Dict, Any, List, Optional, Union
import yaml

from app.explainability.explanation_result import ExplanationResult


class ExplanationSerializer:
    """
    Export / Import Manager for ExplanationResult objects across multiple formats.
    """

    @classmethod
    def export_json(cls, result: ExplanationResult, file_path: Optional[str] = None, pretty: bool = False) -> str:
        """Exports ExplanationResult to JSON string or file."""
        indent = 2 if pretty else None
        json_str = result.to_json(indent=indent or 2)

        if file_path:
            os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(json_str)
        return json_str

    @classmethod
    def export_compressed_json(cls, result: ExplanationResult, file_path: str) -> str:
        """Exports ExplanationResult to gzip-compressed JSON file (.json.gz)."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        json_str = result.to_json()
        with gzip.open(file_path, "wt", encoding="utf-8") as f:
            f.write(json_str)
        return file_path

    @classmethod
    def export_csv(cls, result: ExplanationResult, file_path: Optional[str] = None) -> str:
        """Exports feature importances to CSV string or file."""
        return result.to_csv(file_path)

    @classmethod
    def export_yaml(cls, result: ExplanationResult, file_path: Optional[str] = None) -> str:
        """Exports ExplanationResult to YAML string or file."""
        data_dict = result.to_dict()
        yaml_str = yaml.dump(data_dict, sort_keys=False)

        if file_path:
            os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(yaml_str)
        return yaml_str

    @classmethod
    def export_markdown(cls, result: ExplanationResult, file_path: Optional[str] = None) -> str:
        """Exports explanation summary into GitHub Flavored Markdown."""
        lines = [
            f"# XAI Explanation Report: `{result.explanation_method}`",
            "",
            f"- **Timestamp**: `{result.timestamp}`",
            f"- **Execution Time**: `{result.execution_time:.4f} seconds`",
            f"- **Confidence**: `{result.confidence:.4f}`",
            f"- **Predicted Class**: `{result.class_label}`",
            f"- **Experiment ID**: `{result.experiment_id or 'N/A'}`",
            "",
            "## Top Feature Importances",
            "",
            "| Rank | Feature Name | Importance Score | Normalized Score |",
            "|------|--------------|------------------|------------------|",
        ]

        top_feats = result.top_features
        if not top_feats and isinstance(result.feature_importance, dict):
            sorted_imp = sorted(result.feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
            top_feats = sorted_imp[:10]

        for rank, (feat, score) in enumerate(top_feats, 1):
            norm_score = 0.0
            if isinstance(result.normalized_importance, dict):
                norm_score = result.normalized_importance.get(feat, 0.0)
            lines.append(f"| {rank} | `{feat}` | {score:.6f} | {norm_score:.6f} |")

        if result.warnings:
            lines.extend(["", "### Warnings", ""])
            for w in result.warnings:
                lines.append(f"- ⚠️ {w}")

        md_str = "\n".join(lines)
        if file_path:
            os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(md_str)
        return md_str

    @classmethod
    def export_html(cls, result: ExplanationResult, file_path: Optional[str] = None) -> str:
        """Exports explanation summary into HTML webpage."""
        md_content = cls.export_markdown(result)
        html_lines = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "<meta charset='utf-8'>",
            f"<title>XAI Explanation - {result.explanation_method}</title>",
            "<style>",
            "body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; background-color: #f8f9fa; color: #212529; }",
            "h1 { color: #0d6efd; border-bottom: 2px solid #0d6efd; padding-bottom: 10px; }",
            "table { border-collapse: collapse; width: 100%; margin-top: 20px; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }",
            "th, td { padding: 12px 15px; text-align: left; border-bottom: 1px solid #dee2e6; }",
            "th { background-color: #0d6efd; color: white; }",
            "tr:hover { background-color: #f1f3f5; }",
            ".badge { background-color: #e9ecef; padding: 4px 8px; border-radius: 4px; font-family: monospace; }",
            "</style>",
            "</head>",
            "<body>",
            f"<h1>XAI Explanation Report ({result.explanation_method})</h1>",
            f"<p><strong>Confidence:</strong> {result.confidence:.4f} | <strong>Class:</strong> {result.class_label}</p>",
            "<table>",
            "<thead><tr><th>Rank</th><th>Feature Name</th><th>Importance Score</th><th>Normalized Score</th></tr></thead>",
            "<tbody>",
        ]

        top_feats = result.top_features
        if not top_feats and isinstance(result.feature_importance, dict):
            sorted_imp = sorted(result.feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
            top_feats = sorted_imp[:10]

        for rank, (feat, score) in enumerate(top_feats, 1):
            norm = result.normalized_importance.get(feat, 0.0) if isinstance(result.normalized_importance, dict) else 0.0
            html_lines.append(f"<tr><td>{rank}</td><td><span class='badge'>{feat}</span></td><td>{score:.6f}</td><td>{norm:.6f}</td></tr>")

        html_lines.extend(["</tbody>", "</table>", "</body>", "</html>"])
        html_str = "\n".join(html_lines)

        if file_path:
            os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(html_str)
        return html_str

    @classmethod
    def import_json(cls, source: str) -> ExplanationResult:
        """Imports ExplanationResult from JSON string or file path."""
        if os.path.exists(source):
            with open(source, "r", encoding="utf-8") as f:
                return ExplanationResult.from_json(f.read())
        return ExplanationResult.from_json(source)

    @classmethod
    def import_compressed_json(cls, file_path: str) -> ExplanationResult:
        """Imports ExplanationResult from a gzip-compressed JSON file."""
        with gzip.open(file_path, "rt", encoding="utf-8") as f:
            return ExplanationResult.from_json(f.read())

    @classmethod
    def import_yaml(cls, source: str) -> ExplanationResult:
        """Imports ExplanationResult from YAML string or file path."""
        if os.path.exists(source):
            with open(source, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        else:
            data = yaml.safe_load(source)
        return ExplanationResult.from_dict(data)

    @classmethod
    def import_dict(cls, data: Dict[str, Any]) -> ExplanationResult:
        """Imports ExplanationResult from dictionary."""
        return ExplanationResult.from_dict(data)

    @classmethod
    def export_batch_json(cls, results: List[ExplanationResult], file_path: str) -> str:
        """Exports list of ExplanationResults to batch JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        data = [r.to_dict() for r in results]
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return file_path
