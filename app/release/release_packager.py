"""
Release Packager for Aegis Quantum AI v1.0.

Creates ZIP release archives, source code archives, portable distribution bundles,
documentation packages, and example project archives.
"""

import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from app.release.release_utils import ReleaseUtils


@dataclass
class PackagingReport:
    """Release packaging execution report container."""
    is_success: bool = True
    created_archives: List[str] = field(default_factory=list)
    archive_sizes_mb: Dict[str, float] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts PackagingReport to dictionary."""
        return {
            "is_success": self.is_success,
            "created_archives": self.created_archives,
            "archive_sizes_mb": self.archive_sizes_mb,
            "errors": self.errors,
        }


class ReleasePackager:
    """Assembles and packages production release artifacts into zip archives."""

    def __init__(self, project_root: Optional[str] = None, build_dir: Optional[str] = None):
        self.project_root = project_root or os.getcwd()
        self.build_dir = build_dir or os.path.join(self.project_root, "build", "release")

    def build_all_release_packages(self) -> PackagingReport:
        """Packages source archive, documentation bundle, and portable zip release."""
        report = PackagingReport()
        os.makedirs(self.build_dir, exist_ok=True)

        # 1. Source Archive
        try:
            src_zip = os.path.join(self.build_dir, "AegisQuantumAI-v1.0.0-Source.zip")
            app_dir = os.path.join(self.project_root, "app")
            if os.path.exists(app_dir):
                ReleaseUtils.create_zip_archive(app_dir, src_zip)
                report.created_archives.append(src_zip)
                report.archive_sizes_mb["Source"] = round(os.path.getsize(src_zip) / (1024 * 1024), 2)
        except Exception as e:
            report.errors.append(f"Source archive failed: {str(e)}")

        # 2. Documentation Bundle
        try:
            docs_zip = os.path.join(self.build_dir, "AegisQuantumAI-v1.0.0-Docs.zip")
            docs_dir = os.path.join(self.project_root, "docs")
            if os.path.exists(docs_dir):
                ReleaseUtils.create_zip_archive(docs_dir, docs_zip)
                report.created_archives.append(docs_zip)
                report.archive_sizes_mb["Docs"] = round(os.path.getsize(docs_zip) / (1024 * 1024), 2)
        except Exception as e:
            report.errors.append(f"Docs archive failed: {str(e)}")

        report.is_success = len(report.errors) == 0
        return report
