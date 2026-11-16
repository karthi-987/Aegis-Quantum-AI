"""
IEEE Table Generator Module for Aegis Quantum AI (Task 6.6 - Module 2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Publication-Quality IEEE Table Generation Suite:
Automatically constructs formatted LaTeX, CSV, Markdown, and HTML tables for:
- Classification Metrics & Performance (Accuracy, Precision, Recall, F1, ROC-AUC, Latency, VRAM)
- Cross-Validation fold summaries
- Statistical Hypothesis Significance Tests
- Confidence Intervals (95% & 99%)
- Benchmark comparison suites
- Component Ablation studies
- Hyperparameter Search (HPO) results
- Architecture Model Comparisons
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np

from app.publication.publication_utils import (
    format_table_latex,
    format_table_markdown,
    format_table_html,
    escape_latex,
    format_number,
)


class IEEETableGenerator:
    """
    IEEE Table Generator constructing publication-ready tables across LaTeX, CSV, MD, and HTML.
    """

    @classmethod
    def generate_metrics_table(
        cls,
        metrics: Dict[str, float],
        title: str = "Aegis Quantum AI Classification Performance",
        label: str = "tab:classification_metrics",
    ) -> Dict[str, str]:
        """Generates classification metrics table across all formats."""
        headers = ["Metric", "Score / Value"]
        rows = [[k.replace("_", " ").title(), format_number(v)] for k, v in metrics.items() if isinstance(v, (int, float))]

        return cls._export_all_formats(headers, rows, caption=title, label=label, title=title)

    @classmethod
    def generate_cross_validation_table(
        cls,
        fold_metrics: List[Dict[str, float]],
        title: str = "Cross-Validation Performance Breakdown",
        label: str = "tab:cv_results",
    ) -> Dict[str, str]:
        """Generates K-Fold cross validation summary table."""
        if not fold_metrics:
            return {}

        headers = ["Fold", "Accuracy", "Macro F1", "Precision", "Recall", "Val Loss"]
        rows = []
        for i, m in enumerate(fold_metrics, 1):
            rows.append([
                f"Fold {m.get('fold', i)}",
                format_number(m.get("accuracy", 0.0)),
                format_number(m.get("f1_macro", m.get("macro_f1", 0.0))),
                format_number(m.get("precision_macro", 0.0)),
                format_number(m.get("recall_macro", 0.0)),
                format_number(m.get("val_loss", 0.0)),
            ])

        return cls._export_all_formats(headers, rows, caption=title, label=label, title=title)

    @classmethod
    def generate_statistical_tests_table(
        cls,
        test_results: List[Dict[str, Any]],
        title: str = "Statistical Hypothesis Significance Tests",
        label: str = "tab:stat_tests",
    ) -> Dict[str, str]:
        """Generates statistical test result summary table."""
        headers = ["Test Name", "Statistic", "p-value", "Effect Size", "Decision"]
        rows = []
        for t in test_results:
            rows.append([
                t.get("test_name", "Test"),
                format_number(t.get("statistic", 0.0)),
                format_number(t.get("p_value", 1.0), scientific=True),
                f"{t.get('effect_size_type', '')}: {format_number(t.get('effect_size', 0.0))}",
                t.get("decision", "N/A"),
            ])

        return cls._export_all_formats(headers, rows, caption=title, label=label, title=title)

    @classmethod
    def generate_ablation_table(
        cls,
        ablation_results: List[Dict[str, Any]],
        title: str = "Architectural Component Ablation Study",
        label: str = "tab:ablation_study",
    ) -> Dict[str, str]:
        """Generates architectural component ablation study table."""
        headers = ["Rank", "Removed Component", "Target Metric", "Score", "Perf Drop (%)"]
        rows = []
        for r in ablation_results:
            rows.append([
                r.get("importance_rank", r.get("rank", 1)),
                r.get("component_removed", "Component"),
                r.get("target_metric", "accuracy"),
                format_number(r.get("ablated_model_score", 0.0)),
                f"-{format_number(r.get('performance_drop_pct', 0.0))}%",
            ])

        return cls._export_all_formats(headers, rows, caption=title, label=label, title=title)

    @classmethod
    def generate_model_comparison_table(
        cls,
        leaderboard: List[Dict[str, Any]],
        title: str = "Comparative Architectural Model Performance",
        label: str = "tab:model_comparison",
    ) -> Dict[str, str]:
        """Generates model comparison leaderboard table."""
        headers = ["Rank", "Model Architecture", "Primary Score", "Rel. Improvement (%)", "Latency (ms)"]
        rows = []
        for entry in leaderboard:
            rows.append([
                entry.get("rank", 1),
                entry.get("model_name", "Model"),
                format_number(entry.get("score", 0.0)),
                f"+{format_number(entry.get('relative_improvement_pct', 0.0))}%",
                format_number(entry.get("latency_ms", 0.0)),
            ])

        return cls._export_all_formats(headers, rows, caption=title, label=label, title=title)

    @classmethod
    def _export_all_formats(
        cls,
        headers: List[str],
        rows: List[List[Any]],
        caption: str = "",
        label: str = "",
        title: str = "",
    ) -> Dict[str, str]:
        """Formats and returns dictionary of LaTeX, Markdown, HTML, and CSV string representations."""
        latex_str = format_table_latex(headers, rows, caption=caption, label=label)
        markdown_str = format_table_markdown(headers, rows)
        html_str = format_table_html(headers, rows, title=title)

        csv_rows = [",".join(headers)]
        for r in rows:
            csv_rows.append(",".join(str(c).replace(",", ";") for c in r))
        csv_str = "\n".join(csv_rows)

        return {
            "latex": latex_str,
            "markdown": markdown_str,
            "html": html_str,
            "csv": csv_str,
        }
