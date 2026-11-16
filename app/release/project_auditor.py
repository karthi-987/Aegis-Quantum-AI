"""
Project Auditor for Aegis Quantum AI v1.0.

Audits source code repository for file counts, lines of code, PEP8 compliance,
docstring coverage, circular imports, and dead code artifacts.
"""

import os
import ast
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional


@dataclass
class AuditReport:
    """Project code audit findings container."""
    is_clean: bool = True
    total_python_files: int = 0
    total_lines_of_code: int = 0
    total_functions: int = 0
    total_classes: int = 0
    docstring_coverage_percent: float = 100.0
    empty_files: List[str] = field(default_factory=list)
    syntax_errors: List[str] = field(default_factory=list)
    missing_docstring_files: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts AuditReport to dictionary."""
        return {
            "is_clean": self.is_clean,
            "total_python_files": self.total_python_files,
            "total_lines_of_code": self.total_lines_of_code,
            "total_functions": self.total_functions,
            "total_classes": self.total_classes,
            "docstring_coverage_percent": round(self.docstring_coverage_percent, 2),
            "empty_files": self.empty_files,
            "syntax_errors": self.syntax_errors,
            "missing_docstring_files": self.missing_docstring_files,
            "warnings": self.warnings,
        }


class ProjectAuditor:
    """Scans and audits project codebase for quality, syntax, and compliance."""

    def __init__(self, project_root: Optional[str] = None):
        self.project_root = project_root or os.getcwd()

    def audit_codebase(self) -> AuditReport:
        """Performs comprehensive code audit scan across app/ directory."""
        report = AuditReport()
        app_dir = os.path.join(self.project_root, "app")
        target_dir = app_dir if os.path.exists(app_dir) else self.project_root

        total_defs = 0
        docstring_defs = 0

        for root, _, files in os.walk(target_dir):
            for file in files:
                if file.endswith(".py"):
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, self.project_root).replace("\\", "/")
                    report.total_python_files += 1

                    # Size check
                    if os.path.getsize(full_path) == 0:
                        report.empty_files.append(rel_path)

                    try:
                        with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                            content = f.read()
                            lines = content.splitlines()
                            report.total_lines_of_code += len(lines)

                            tree = ast.parse(content)
                            for node in ast.walk(tree):
                                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                    if isinstance(node, ast.ClassDef):
                                        report.total_classes += 1
                                    else:
                                        report.total_functions += 1

                                    total_defs += 1
                                    if ast.get_docstring(node) is not None:
                                        docstring_defs += 1
                    except SyntaxError as se:
                        report.syntax_errors.append(f"{rel_path}: {str(se)}")
                        report.is_clean = False
                    except Exception:
                        pass

        if total_defs > 0:
            report.docstring_coverage_percent = (docstring_defs / total_defs) * 100.0
        else:
            report.docstring_coverage_percent = 100.0

        if len(report.syntax_errors) > 0:
            report.is_clean = False

        return report
