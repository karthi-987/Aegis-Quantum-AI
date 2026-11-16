"""
Explanation Report Generator Module for Aegis Quantum AI (Task 5.1 & Task 5.4).

Exports explanation_report.json, explanation_report.md, feature_importance.csv, prediction_explanation.txt, and summary.html.
"""

from datetime import datetime, timezone
import json
import os
from typing import Dict, Any, List
import pandas as pd
from app.core.logging import logger


class ExplanationReportGenerator:
    """
    XAI Explanation Report Generator.

    Generates explanation_report.json, explanation_report.md, feature_importance.csv, prediction_explanation.txt, and summary.html.
    """

    @classmethod
    def generate_all_reports(
        cls,
        results: Dict[str, Any],
        output_dir: str = "results/explainability",
    ) -> Dict[str, str]:
        """
        Generates and saves all 5 explanation report artifacts.

        Parameters
        ----------
        results : Dict[str, Any]
            Complete XAI results dictionary.
        output_dir : str, default='results/explainability'

        Returns
        -------
        Dict[str, str]
            Generated file paths dictionary.
        """
        os.makedirs(output_dir, exist_ok=True)

        report_paths = {
            "explanation_report_json": os.path.join(output_dir, "explanation_report.json"),
            "explanation_report_md": os.path.join(output_dir, "explanation_report.md"),
            "feature_importance_csv": os.path.join(output_dir, "feature_importance.csv"),
            "prediction_explanation_txt": os.path.join(output_dir, "prediction_explanation.txt"),
            "summary_html": os.path.join(output_dir, "summary.html"),
        }

        # 1. JSON Report
        with open(report_paths["explanation_report_json"], "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

        # 2. Markdown Report
        cls._write_markdown_report(results, report_paths["explanation_report_md"])

        # 3. CSV Report for Feature Importance
        feat_imp = results.get("feature_importance", {}).get("global_importance", {})
        df_imp = pd.DataFrame([{"feature": k, "importance": v} for k, v in feat_imp.items()])
        df_imp.to_csv(report_paths["feature_importance_csv"], index=False)

        # 4. ASCII Text Explanation File
        cls._write_text_explanation(results, report_paths["prediction_explanation_txt"])

        # 5. Rich HTML Summary
        cls._write_html_summary(results, report_paths["summary_html"])

        logger.info(f"[ExplanationReportGenerator] Successfully generated all 5 XAI reports in '{output_dir}'.")
        return report_paths

    @staticmethod
    def _write_markdown_report(results: Dict[str, Any], file_path: str) -> None:
        """Writes Markdown explanation report file."""
        pred = results.get("prediction", {})
        top_10 = results.get("feature_importance", {}).get("top_10_features", [])
        sal = results.get("saliency", {})

        md_lines = [
            "# Aegis Quantum AI — Explainable AI (XAI) Report",
            f"**Timestamp**: `{datetime.now(timezone.utc).isoformat()}`",
            "",
            "## 1. Threat Classification Prediction",
            f"- **Predicted Class**: `{pred.get('predicted_label', 'Unknown')}`",
            f"- **Confidence Score**: `{pred.get('confidence', 0.0):.4f}`",
            "",
            "## 2. Top Threat Feature Indicators",
            "| Rank | Feature Name | Importance Score |",
            "|------|--------------|------------------|",
        ]

        for rank, (feat, score) in enumerate(top_10, 1):
            md_lines.append(f"| {rank:02d} | {feat} | {score:.4f} |")

        md_lines.extend([
            "",
            "## 3. Explanation Methods Summary",
            "- **Gradient Saliency**: Computed Vanilla, Integrated Gradients, and SmoothGrad saliency maps.",
            "- **Threat Attention Refinement**: Extracted Multi-head attention matrices and heatmaps.",
            "- **SHAP & LIME**: Local Shapley feature attributions and tabular LIME local surrogate explanations.",
        ])

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")

    @staticmethod
    def _write_text_explanation(results: Dict[str, Any], file_path: str) -> None:
        """Writes formatted ASCII text explanation file."""
        top_10 = results.get("feature_importance", {}).get("top_10_features", [])
        hybrid = results.get("quantum_importance", {}).get("hybrid_contributions_pct", {})
        lime_info = results.get("lime_explanation", {})

        lines = [
            "==========================================================================",
            "             AEGIS QUANTUM AI — EXPLAINABLE AI (XAI) REPORT              ",
            "==========================================================================",
            f"Timestamp          : {datetime.now(timezone.utc).isoformat()}",
            "--------------------------------------------------------------------------",
            "TOP-10 CYBER THREAT FEATURE INDICATORS:",
        ]

        for rank, (feat, score) in enumerate(top_10, 1):
            lines.append(f"  Rank {rank:02d} | {feat:<20} | Importance: {score:.4f}")

        lines.extend([
            "--------------------------------------------------------------------------",
            "HYBRID QUANTUM-CLASSICAL CONTRIBUTION BREAKDOWN:",
        ])

        for comp, pct in hybrid.items():
            lines.append(f"  {comp:<45} : {pct:.2f}%")

        if lime_info:
            lines.extend([
                "--------------------------------------------------------------------------",
                "LOCAL PREDICTION INTERPRETATION (LIME):",
                f"  Predicted Threat Class : {lime_info.get('predicted_class_name', 'N/A')}",
            ])

        lines.append("==========================================================================")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    @staticmethod
    def _write_html_summary(results: Dict[str, Any], file_path: str) -> None:
        """Writes rich HTML XAI summary dashboard."""
        pred = results.get("prediction", {})

        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Aegis Quantum AI — XAI Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 30px; background-color: #0f172a; color: #f8fafc; }}
        h1 {{ color: #38bdf8; border-bottom: 2px solid #38bdf8; padding-bottom: 10px; }}
        .card {{ background: #1e293b; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); }}
        .metric-val {{ font-size: 24px; font-weight: bold; color: #4ade80; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #334155; }}
        th {{ background-color: #334155; color: #38bdf8; }}
    </style>
</head>
<body>
    <h1>Aegis Quantum AI — Explainable AI (XAI) Report</h1>
    <div class="card">
        <h2>Threat Prediction Summary</h2>
        <p>Predicted Class: <span class="metric-val">{pred.get('predicted_label', 'N/A')}</span></p>
        <p>Confidence Score: <span class="metric-val">{pred.get('confidence', 0.0):.4f}</span></p>
    </div>
</body>
</html>
"""
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html_content)
