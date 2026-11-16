"""
Optimization Report Generator Module for Aegis Quantum AI (Tasks 5.3 + 6.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Multi-Format Optimization Report Generator:
Generates comprehensive optimization reports:
- Optimization summary (ASCII & JSON)
- Top-K configurations table
- Parameter importance estimation
- Search convergence history
- Optimization timeline & correlation analysis
- Best configuration report

Exports: JSON, CSV, Markdown, HTML.
"""

from datetime import datetime, timezone
import json
import math
import os
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from app.optimization.optimization_utils import ensure_dir, safe_json_serialize, compute_statistics
from app.core.logging import logger


class OptimizationReportGenerator:
    """
    Hyperparameter Optimization Report Generator supporting Tasks 5.3 and 6.4.

    Exports JSON, CSV, Markdown, and HTML report artifacts.
    """

    @classmethod
    def generate_reports(
        cls,
        algorithm: str,
        best_params: Dict[str, Any],
        best_score: float,
        trial_history: List[Dict[str, Any]],
        output_dir: str = "results/optimization",
    ) -> Dict[str, str]:
        """
        Generates and saves optimization report files for Task 5.3 & 6.4.

        Parameters
        ----------
        algorithm : str
        best_params : Dict[str, Any]
        best_score : float
        trial_history : List[Dict[str, Any]]
        output_dir : str, default='results/optimization'

        Returns
        -------
        Dict[str, str]
            Generated report file paths dictionary.
        """
        output_dir = ensure_dir(output_dir)

        report_paths = {
            "optimization_report_json": os.path.join(output_dir, "optimization_report.json"),
            "best_parameters_json": os.path.join(output_dir, "best_parameters.json"),
            "trial_history_csv": os.path.join(output_dir, "trial_history.csv"),
            "optimization_summary_txt": os.path.join(output_dir, "optimization_summary.txt"),
            "optimization_report_md": os.path.join(output_dir, "optimization_report.md"),
            "optimization_report_html": os.path.join(output_dir, "optimization_report.html"),
        }

        now_str = datetime.now(timezone.utc).isoformat()

        # Compute Top-K configurations
        top_k = cls._compute_top_k(trial_history, k=5)
        param_importance = cls._compute_parameter_importance(trial_history)

        full_report = {
            "timestamp": now_str,
            "algorithm": algorithm,
            "best_score": round(float(best_score), 4),
            "best_parameters": safe_json_serialize(best_params),
            "total_trials": len(trial_history),
            "top_k_configurations": top_k,
            "parameter_importance": param_importance,
            "trial_summary": safe_json_serialize(trial_history),
        }

        # 1. Full Report JSON
        with open(report_paths["optimization_report_json"], "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(full_report), f, indent=4)

        # 2. Best Parameters JSON
        with open(report_paths["best_parameters_json"], "w", encoding="utf-8") as f:
            json.dump(safe_json_serialize(best_params), f, indent=4)

        # 3. Trial History CSV
        if trial_history:
            df = pd.DataFrame([safe_json_serialize(t) for t in trial_history])
            df.to_csv(report_paths["trial_history_csv"], index=False)

        # 4. Summary Text File
        cls._write_summary_txt(algorithm, best_score, best_params, len(trial_history), report_paths["optimization_summary_txt"])

        # 5. Markdown Report
        cls._write_markdown_report(algorithm, best_score, best_params, top_k, param_importance, report_paths["optimization_report_md"])

        # 6. HTML Report
        cls._write_html_report(algorithm, best_score, best_params, top_k, param_importance, report_paths["optimization_report_html"])

        logger.info(f"[OptimizationReportGenerator] Generated multi-format optimization reports in '{output_dir}'.")
        return report_paths

    @staticmethod
    def _compute_top_k(trial_history: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
        """Computes top-K trial configurations sorted by val_loss / best_score."""
        if not trial_history:
            return []

        def get_score(t: Dict[str, Any]) -> float:
            if "val_loss" in t:
                return float(t["val_loss"])
            metrics = t.get("metrics", {})
            return float(metrics.get("val_loss", metrics.get("best_val_loss", 999.0)))

        sorted_history = sorted(trial_history, key=get_score)
        return safe_json_serialize(sorted_history[:k])

    @staticmethod
    def _compute_parameter_importance(trial_history: List[Dict[str, Any]]) -> Dict[str, float]:
        """Estimates parameter importance based on correlation with target loss metric."""
        if not trial_history or len(trial_history) < 3:
            return {}

        importance: Dict[str, float] = {}
        # Collect all parameter keys
        sample_params = {}
        for t in trial_history:
            params = t.get("configuration", {k: v for k, v in t.items() if k not in ("trial_number", "status", "val_loss", "val_acc", "val_f1", "duration_sec")})
            sample_params.update(params)

        for param_key in sample_params.keys():
            param_vals = []
            scores = []
            for t in trial_history:
                params = t.get("configuration", t)
                val = params.get(param_key)
                if isinstance(val, (int, float)):
                    param_vals.append(float(val))
                    score = float(t.get("val_loss", t.get("metrics", {}).get("val_loss", 0.0)))
                    scores.append(score)

            if len(param_vals) >= 3 and len(set(param_vals)) > 1:
                corr = abs(float(np.corrcoef(param_vals, scores)[0, 1]))
                if not math.isnan(corr):
                    importance[param_key] = round(corr, 4)
                else:
                    importance[param_key] = 0.05
            else:
                importance[param_key] = 0.01

        total = sum(importance.values()) or 1.0
        return {k: round(v / total, 4) for k, v in sorted(importance.items(), key=lambda x: x[1], reverse=True)}

    @staticmethod
    def _write_summary_txt(
        algo: str,
        best_score: float,
        best_params: Dict[str, Any],
        total_trials: int,
        file_path: str,
    ) -> None:
        """Writes ASCII summary report text file."""
        lines = [
            "==========================================================================",
            "       AEGIS QUANTUM AI — HYPERPARAMETER OPTIMIZATION SUMMARY             ",
            "==========================================================================",
            f"Optimization Algorithm : {algo.upper()}",
            f"Timestamp              : {datetime.now(timezone.utc).isoformat()}",
            f"Total Trials Executed  : {total_trials}",
            f"Best Target Metric Score: {best_score:.4f}",
            "--------------------------------------------------------------------------",
            "OPTIMAL HYPERPARAMETER CONFIGURATION:",
        ]

        for k, v in best_params.items():
            lines.append(f"  - {k:<25}: {v}")

        lines.append("==========================================================================")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    @classmethod
    def _write_markdown_report(
        cls,
        algo: str,
        best_score: float,
        best_params: Dict[str, Any],
        top_k: List[Dict[str, Any]],
        param_importance: Dict[str, float],
        file_path: str,
    ) -> None:
        """Writes GitHub-Flavored Markdown optimization report."""
        md_lines = [
            "# Aegis Quantum AI — Hyperparameter Optimization Report",
            "",
            f"**Algorithm**: `{algo.upper()}`  ",
            f"**Generated**: `{datetime.now(timezone.utc).isoformat()}`  ",
            f"**Best Score**: `{best_score:.4f}`",
            "",
            "## 1. Best Configuration",
            "",
            "| Parameter | Optimal Value |",
            "| :--- | :--- |",
        ]

        for k, v in best_params.items():
            md_lines.append(f"| `{k}` | `{v}` |")

        md_lines.extend([
            "",
            "## 2. Top-K Configurations",
            "",
            "| Rank | Trial ID | Val Loss | Val Acc | Key Hyperparameters |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])

        for i, t in enumerate(top_k, 1):
            tid = t.get("trial_id", t.get("trial_number", i))
            loss = t.get("val_loss", t.get("metrics", {}).get("val_loss", 0.0))
            acc = t.get("val_acc", t.get("metrics", {}).get("val_acc", 0.0))
            md_lines.append(f"| {i} | #{tid} | {loss:.4f} | {acc:.4f} | `{list(t.keys())[:3]}` |")

        md_lines.extend([
            "",
            "## 3. Parameter Importance",
            "",
            "| Parameter | Relative Importance Weight |",
            "| :--- | :--- |",
        ])

        for k, weight in param_importance.items():
            md_lines.append(f"| `{k}` | {weight:.4f} |")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")

    @classmethod
    def _write_html_report(
        cls,
        algo: str,
        best_score: float,
        best_params: Dict[str, Any],
        top_k: List[Dict[str, Any]],
        param_importance: Dict[str, float],
        file_path: str,
    ) -> None:
        """Writes styled HTML optimization report."""
        param_rows = "".join(f"<tr><td><code>{k}</code></td><td><code>{v}</code></td></tr>" for k, v in best_params.items())
        imp_rows = "".join(f"<tr><td><code>{k}</code></td><td>{w:.4f}</td></tr>" for k, w in param_importance.items())

        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Aegis Quantum AI — Optimization Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 40px; }}
        h1 {{ color: #38bdf8; }}
        h2 {{ color: #818cf8; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
        th, td {{ padding: 12px 16px; text-align: left; border-bottom: 1px solid #334155; }}
        th {{ background: #334155; color: #38bdf8; }}
        code {{ background: #090d16; padding: 2px 6px; border-radius: 4px; color: #a7f3d0; }}
        .metric-badge {{ background: #0369a1; color: #fff; padding: 4px 12px; border-radius: 12px; font-weight: bold; }}
    </style>
</head>
<body>
    <h1>Aegis Quantum AI — Optimization Report</h1>
    <p>Algorithm: <strong>{algo.upper()}</strong> | Best Score: <span class="metric-badge">{best_score:.4f}</span></p>
    
    <h2>Optimal Configuration</h2>
    <table>
        <thead><tr><th>Parameter</th><th>Optimal Value</th></tr></thead>
        <tbody>{param_rows}</tbody>
    </table>

    <h2>Parameter Importance</h2>
    <table>
        <thead><tr><th>Parameter</th><th>Importance Score</th></tr></thead>
        <tbody>{imp_rows}</tbody>
    </table>
</body>
</html>"""

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html_content)
