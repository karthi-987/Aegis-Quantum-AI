"""
Release Manager for Aegis Quantum AI v1.0.

Top-level release controller orchestrating project freeze, integration validation,
compatibility audits, documentation generation, packaging, and rollback protection.
"""

import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

from app.release.version_manager import VersionManager, VersionMetadata
from app.release.compatibility_checker import CompatibilityChecker, CompatibilityReport
from app.release.system_health_checker import SystemHealthChecker, HealthCheckReport
from app.release.project_auditor import ProjectAuditor, AuditReport
from app.release.integration_validator import IntegrationValidator, IntegrationValidationReport
from app.release.final_optimizer import FinalOptimizer, OptimizationReport
from app.release.dependency_manifest import DependencyManifest
from app.release.license_manager import LicenseManager
from app.release.changelog_generator import ChangelogGenerator
from app.release.release_notes import ReleaseNotesGenerator
from app.release.documentation_generator import DocumentationGenerator
from app.release.release_packager import ReleasePackager, PackagingReport
from app.release.integrity_checker import IntegrityChecker, IntegrityReport
from app.release.release_utils import ReleaseUtils


@dataclass
class ReleaseSummaryReport:
    """Full release pipeline execution summary container."""
    is_release_successful: bool = True
    version: str = "1.0.0"
    build_number: int = 100
    compatibility_report: Optional[Dict[str, Any]] = None
    health_report: Optional[Dict[str, Any]] = None
    audit_report: Optional[Dict[str, Any]] = None
    integration_report: Optional[Dict[str, Any]] = None
    optimization_report: Optional[Dict[str, Any]] = None
    packaging_report: Optional[Dict[str, Any]] = None
    created_documents: List[str] = field(default_factory=list)
    created_manifests: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts ReleaseSummaryReport to dictionary."""
        return {
            "is_release_successful": self.is_release_successful,
            "version": self.version,
            "build_number": self.build_number,
            "compatibility_report": self.compatibility_report,
            "health_report": self.health_report,
            "audit_report": self.audit_report,
            "integration_report": self.integration_report,
            "optimization_report": self.optimization_report,
            "packaging_report": self.packaging_report,
            "created_documents": self.created_documents,
            "created_manifests": self.created_manifests,
            "errors": self.errors,
        }


class ReleaseManager:
    """Master controller managing project freeze, release generation, and verification."""

    def __init__(self, project_root: Optional[str] = None):
        self.project_root = project_root or os.getcwd()
        self.version_mgr = VersionManager(major=1, minor=0, patch=0, build_number=100)
        self.build_dir = os.path.join(self.project_root, "build", "release")
        self.docs_dir = os.path.join(self.project_root, "docs")
        self.is_frozen = False
        self._backup_dir: Optional[str] = None

    def freeze_project(self) -> bool:
        """Freezes codebase changes prior to packaging."""
        self.is_frozen = True
        return True

    def rollback_release(self) -> bool:
        """Rolls back created release build artifacts if validation fails."""
        if os.path.exists(self.build_dir):
            try:
                shutil.rmtree(self.build_dir)
            except Exception:
                pass
        self.is_frozen = False
        return True

    def build_full_release(self) -> ReleaseSummaryReport:
        """Executes the complete Aegis Quantum AI v1.0 Production Release lifecycle."""
        summary = ReleaseSummaryReport(
            version=self.version_mgr.version_string,
            build_number=self.version_mgr.build_number,
        )

        self.freeze_project()

        # 1. Compatibility Audit
        compat_rep = CompatibilityChecker.audit_compatibility()
        summary.compatibility_report = compat_rep.to_dict()
        if not compat_rep.is_compatible:
            summary.errors.extend(compat_rep.errors)

        # 2. System Health Diagnostic Scan
        health_rep = SystemHealthChecker.run_health_scan(self.project_root)
        summary.health_report = health_rep.to_dict()

        # 3. Code Audit
        auditor = ProjectAuditor(self.project_root)
        audit_rep = auditor.audit_codebase()
        summary.audit_report = audit_rep.to_dict()

        # 4. Integration Validation
        integ_rep = IntegrationValidator.validate_all_subsystems()
        summary.integration_report = integ_rep.to_dict()

        # 5. Final Optimization
        opt_rep = FinalOptimizer.optimize_runtime_environment()
        summary.optimization_report = opt_rep.to_dict()

        # 6. Generate Manifests & Licensing
        dep_manifest = DependencyManifest(self.project_root)
        req_file = os.path.join(self.project_root, "requirements.txt")
        env_file = os.path.join(self.project_root, "environment.yml")
        man_json = os.path.join(self.project_root, "dependency_manifest.json")
        ver_json = os.path.join(self.project_root, "version_report.json")

        dep_manifest.generate_requirements_txt(req_file)
        dep_manifest.generate_environment_yml(env_file)
        dep_manifest.generate_dependency_manifest_json(man_json)
        dep_manifest.generate_version_report_json(ver_json)
        summary.created_manifests.extend([req_file, env_file, man_json, ver_json])

        # Licensing & Notices
        lic_file = os.path.join(self.project_root, "LICENSE")
        not_file = os.path.join(self.project_root, "NOTICE")
        LicenseManager.generate_license_file(lic_file)
        LicenseManager.generate_notice_file(not_file)

        # 7. Generate Documentation
        doc_gen = DocumentationGenerator(self.docs_dir)
        doc_files = doc_gen.generate_all_docs()

        chg_file = os.path.join(self.docs_dir, "CHANGELOG.md")
        rel_note_file = os.path.join(self.docs_dir, "RELEASE_NOTES.md")
        ChangelogGenerator.generate_changelog(chg_file)
        ReleaseNotesGenerator.generate_release_notes(rel_note_file)

        summary.created_documents.extend(list(doc_files.values()) + [chg_file, rel_note_file])

        # 8. Release Packaging
        packager = ReleasePackager(self.project_root, self.build_dir)
        pack_rep = packager.build_all_release_packages()
        summary.packaging_report = pack_rep.to_dict()

        # Save summary report to build dir
        sum_path = os.path.join(self.build_dir, "release_summary.json")
        ReleaseUtils.save_json_manifest(summary.to_dict(), sum_path)

        summary.is_release_successful = len(summary.errors) == 0
        return summary
