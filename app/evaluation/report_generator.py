"""
Evaluation Report Generator Module for Aegis Quantum AI (Task 4.6).

Saves JSON, CSV, and formatted text report artifacts for publication and performance analysis.
"""

from datetime import datetime, timezone
import json
import os
from typing import Dict, Any
import pandas as pd
from app.core.logging import logger


class EvaluationReportGenerator:
    """
    Evaluation Report Generator.

    Generates evaluation_report.json, metrics.json, classification_report.txt, and evaluation_summary.csv.
    """

    @classmethod
    def generate_all_reports(
        cls,
        results: Dict[str, Any],
        output_dir: str = "results/evaluation",
    ) -> Dict[str, str]:
        """
        Exports evaluation report artifacts to output_dir.

        Parameters
        ----------
        results : Dict[str, Any]
            Complete evaluation results dictionary.
        output_dir : str, default='results/evaluation'

        Returns
        -------
        Dict[str, str]
            Dictionary of generated file paths.
        """
        os.makedirs(output_dir, exist_ok=True)

        report_paths = {
            "evaluation_report_json": os.path.join(output_dir, "evaluation_report.json"),
            "metrics_json": os.path.join(output_dir, "metrics.json"),
            "classification_report_txt": os.path.join(output_dir, "classification_report.txt"),
            "evaluation_summary_csv": os.path.join(output_dir, "evaluation_summary.csv"),
        }

        # 1. Full Evaluation Report JSON
        with open(report_paths["evaluation_report_json"], "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

        # 2. Metrics Only JSON
        metrics_only = results.get("metrics", {})
        with open(report_paths["metrics_json"], "w", encoding="utf-8") as f:
            json.dump(metrics_only, f, indent=4)

        # 3. Formatted Classification Report Text File
        cls._write_text_report(results, report_paths["classification_report_txt"])

        # 4. Evaluation Summary CSV
        cls._write_summary_csv(results, report_paths["evaluation_summary_csv"])

        logger.info(f"[EvaluationReportGenerator] Successfully generated all 4 report files in '{output_dir}'.")
        return report_paths

    @staticmethod
    def _write_text_report(results: Dict[str, Any], file_path: str) -> None:
        """Writes readable ASCII evaluation report text file."""
        metrics = results.get("metrics", {})
        cm_stats = results.get("confusion_matrix", {}).get("per_class_statistics", {})
        pred_stats = results.get("prediction_analysis", {})

        lines = [
            "==========================================================================",
            "                AEGIS QUANTUM AI — MODEL EVALUATION REPORT               ",
            "==========================================================================",
            f"Timestamp          : {datetime.now(timezone.utc).isoformat()}",
            f"Evaluated Samples  : {pred_stats.get('total_samples', 'N/A')}",
            f"Evaluation Time    : {results.get('evaluation_duration_sec', 0.0):.2f} seconds",
            "--------------------------------------------------------------------------",
            "OVERALL METRICS SUMMARY:",
            f"  Accuracy                         : {metrics.get('accuracy', 0.0):.4f}",
            f"  Balanced Accuracy                : {metrics.get('balanced_accuracy', 0.0):.4f}",
            f"  Macro F1-Score                   : {metrics.get('f1_macro', 0.0):.4f}",
            f"  Weighted F1-Score                : {metrics.get('f1_weighted', 0.0):.4f}",
            f"  Macro Precision                  : {metrics.get('precision_macro', 0.0):.4f}",
            f"  Macro Recall                     : {metrics.get('recall_macro', 0.0):.4f}",
            f"  Matthews Correlation Coeff (MCC) : {metrics.get('matthews_correlation_coefficient', 0.0):.4f}",
            f"  Cohen's Kappa                    : {metrics.get('cohen_kappa', 0.0):.4f}",
            f"  Top-3 Accuracy                   : {metrics.get('top3_accuracy', 0.0):.4f}",
            "--------------------------------------------------------------------------",
            "PER-CLASS PERFORMANCE BREAKDOWN:",
            f"{'Class Name':<15} | {'TP':<5} | {'TN':<5} | {'FP':<5} | {'FN':<5} | {'Sens':<6} | {'Spec':<6} | {'Prec':<6}",
            "--------------------------------------------------------------------------",
        ]

        for cls_name, c_stat in cm_stats.items():
            lines.append(
                f"{cls_name:<15} | {c_stat.get('tp', 0):<5} | {c_stat.get('tn', 0):<5} | "
                f"{c_stat.get('fp', 0):<5} | {c_stat.get('fn', 0):<5} | "
                f"{c_stat.get('sensitivity', 0.0):<6.4f} | {c_stat.get('specificity', 0.0):<6.4f} | "
                f"{c_stat.get('precision', 0.0):<6.4f}"
            )

        lines.extend([
            "--------------------------------------------------------------------------",
            "CALIBRATION & CONFIDENCE METRICS:",
            f"  Expected Calibration Error (ECE) : {results.get('calibration', {}).get('expected_calibration_error', 0.0):.4f}",
            f"  Maximum Calibration Error (MCE)  : {results.get('calibration', {}).get('maximum_calibration_error', 0.0):.4f}",
            f"  Mean Prediction Confidence       : {pred_stats.get('mean_confidence', 0.0):.4f}",
            f"  High-Confidence Errors (>80%)    : {pred_stats.get('high_confidence_errors', 0)}",
            "==========================================================================",
        ])

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    @staticmethod
    def _write_summary_csv(results: Dict[str, Any], file_path: str) -> None:
        """Writes evaluation summary metrics to CSV file."""
        flat_dict = {"timestamp": datetime.now(timezone.utc).isoformat()}
        metrics = results.get("metrics", {})
        flat_dict.update(metrics)

        cal = results.get("calibration", {})
        flat_dict["expected_calibration_error"] = cal.get("expected_calibration_error", 0.0)
        flat_dict["maximum_calibration_error"] = cal.get("maximum_calibration_error", 0.0)

        df = pd.DataFrame([flat_dict])
        df.to_csv(file_path, index=False)
