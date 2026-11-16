"""
Experiment Report Generator Module for Aegis Quantum AI (Task 5.2).

Exports experiment_report.json, experiment_summary.txt, experiment_metrics.csv, and system_report.json.
"""

from datetime import datetime, timezone
import json
import os
from typing import Dict, Any
import pandas as pd
from app.experiment.experiment_utils import ensure_dir, safe_json_serialize, generate_timestamp_str
from app.core.logging import logger


class ExperimentReportGenerator:
    """
    Experiment Report Generator.

    Generates experiment_report.json, experiment_summary.txt, experiment_metrics.csv, and system_report.json.
    """

    @classmethod
    def generate_reports(
        cls,
        experiment_id: str,
        config_dict: Dict[str, Any],
        train_history: Dict[str, Any],
        eval_metrics: Dict[str, Any],
        hardware_info: Dict[str, Any],
        output_dir: str = "results/experiments",
    ) -> Dict[str, str]:
        """
        Generates and saves all 4 experiment report files.

        Parameters
        ----------
        experiment_id : str
        config_dict : Dict[str, Any]
        train_history : Dict[str, Any]
        eval_metrics : Dict[str, Any]
        hardware_info : Dict[str, Any]
        output_dir : str, default='results/experiments'

        Returns
        -------
        Dict[str, str]
            Generated report file paths dictionary.
        """
        output_dir = ensure_dir(output_dir)

        report_paths = {
            "experiment_report_json": os.path.join(output_dir, "experiment_report.json"),
            "experiment_summary_txt": os.path.join(output_dir, "experiment_summary.txt"),
            "experiment_metrics_csv": os.path.join(output_dir, "experiment_metrics.csv"),
            "system_report_json": os.path.join(output_dir, "system_report.json"),
        }

        full_report = {
            "experiment_id": experiment_id,
            "timestamp": generate_timestamp_str(),
            "configuration": config_dict,
            "training_summary": train_history,
            "evaluation_metrics": eval_metrics,
            "hardware_info": hardware_info,
        }

        # 1. Full Experiment Report JSON
        with open(report_paths["experiment_report_json"], "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(full_report), f, indent=4)

        # 2. System Report JSON
        with open(report_paths["system_report_json"], "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(hardware_info), f, indent=4)

        # 3. CSV Metrics Export
        metrics_flat = {"experiment_id": experiment_id, "timestamp": generate_timestamp_str()}
        metrics_flat.update(eval_metrics)
        df_metrics = pd.DataFrame([safe_json_serialize(metrics_flat)])
        df_metrics.to_csv(report_paths["experiment_metrics_csv"], index=False)

        # 4. Formatted Summary Text File
        cls._write_summary_txt(experiment_id, config_dict, train_history, eval_metrics, hardware_info, report_paths["experiment_summary_txt"])

        logger.info(f"[ExperimentReportGenerator] Generated all 4 experiment report files in '{output_dir}'.")
        return report_paths

    @staticmethod
    def _write_summary_txt(
        exp_id: str,
        config: Dict[str, Any],
        train: Dict[str, Any],
        eval_m: Dict[str, Any],
        hw: Dict[str, Any],
        file_path: str,
    ) -> None:
        """Writes formatted ASCII experiment summary text file."""
        lines = [
            "==========================================================================",
            "           AEGIS QUANTUM AI — EXPERIMENT SUMMARY REPORT                   ",
            "==========================================================================",
            f"Experiment ID    : {exp_id}",
            f"Timestamp        : {generate_timestamp_str()}",
            f"Device Name      : {hw.get('device_name', 'N/A')}",
            f"PyTorch Version  : {hw.get('pytorch_version', 'N/A')}",
            "--------------------------------------------------------------------------",
            "TRAINING & VALIDATION PERFORMANCE:",
            f"  Total Epochs Completed : {train.get('total_epochs', 'N/A')}",
            f"  Best Validation Loss   : {train.get('best_val_loss', 0.0):.4f}",
            f"  Training Time (min)    : {train.get('total_elapsed_sec', 0.0) / 60.0:.2f}",
            "--------------------------------------------------------------------------",
            "FINAL EVALUATION METRICS:",
            f"  Accuracy               : {eval_m.get('accuracy', 0.0):.4f}",
            f"  Balanced Accuracy      : {eval_m.get('balanced_accuracy', 0.0):.4f}",
            f"  Macro F1-Score         : {eval_m.get('f1_macro', 0.0):.4f}",
            f"  Weighted F1-Score      : {eval_m.get('f1_weighted', 0.0):.4f}",
            f"  MCC                    : {eval_m.get('matthews_correlation_coefficient', 0.0):.4f}",
            "==========================================================================",
        ]

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
