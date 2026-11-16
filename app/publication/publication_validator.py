"""
Publication Validator Module for Aegis Quantum AI (Task 6.6 - Module 8).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Publication Readiness Audit Engine:
Audits complete publication package for submission readiness to IEEE Journals:
- Checks presence of figures, tables, and reference entries
- Validates empirical experiment metadata
- Audits statistical significance tests & confidence intervals
- Validates benchmark baseline results
- Calculates a quantitative Publication Readiness Score (0% to 100%)
"""

from typing import Dict, Any, List


class PublicationValidator:
    """
    Publication Readiness Validator for IEEE Submissions.
    """

    @classmethod
    def validate_publication_package(
        cls,
        package: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Audits publication package artifacts and returns readiness score and issue report.
        """
        issues: List[str] = []
        checks = {
            "has_figures": False,
            "has_tables": False,
            "has_references": False,
            "has_metadata": False,
            "has_statistical_tests": False,
            "has_confidence_intervals": False,
            "has_benchmarks": False,
        }

        # 1. Figures Check
        figures = package.get("figures", {})
        if figures and len(figures) > 0:
            checks["has_figures"] = True
        else:
            issues.append("Missing figures or visualization artifacts.")

        # 2. Tables Check
        tables = package.get("tables", {})
        if tables and len(tables) > 0:
            checks["has_tables"] = True
        else:
            issues.append("Missing formatted tables.")

        # 3. References Check
        citations = package.get("citations", {})
        if citations and len(citations) > 0:
            checks["has_references"] = True
        else:
            issues.append("Missing citation reference entries.")

        # 4. Metadata Check
        summary = package.get("experiment_summary", {})
        if summary and summary.get("environment"):
            checks["has_metadata"] = True
        else:
            issues.append("Missing hardware and software experiment metadata.")

        # 5. Statistical Tests Check
        if package.get("statistical_tests") or "stat_tests" in tables or "statistical_tests" in summary:
            checks["has_statistical_tests"] = True
        else:
            issues.append("Missing statistical hypothesis significance tests.")

        # 6. Confidence Intervals Check
        if package.get("confidence_intervals") or "confidence_intervals" in summary:
            checks["has_confidence_intervals"] = True
        else:
            issues.append("Missing 95% / 99% confidence intervals for primary metrics.")

        # 7. Benchmarks Check
        if package.get("benchmarks") or summary.get("benchmark_results"):
            checks["has_benchmarks"] = True
        else:
            issues.append("Missing comparative benchmark evaluation results.")

        passed_count = sum(1 for v in checks.values() if v)
        total_checks = len(checks)
        readiness_score = round((passed_count / float(total_checks)) * 100.0, 2)

        return {
            "readiness_score_pct": readiness_score,
            "is_ready_for_submission": readiness_score >= 85.0,
            "checks_passed": checks,
            "issues_found": issues,
            "total_checks": total_checks,
        }
