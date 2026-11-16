"""
Aegis Quantum AI — Release Engineering Package (Task 7.8).

Public API surface for production release, build validation, compatibility checks,
licensing, documentation, dependency manifest generation, and packaging.
"""

from app.release.release_utils import ReleaseUtils
from app.release.version_manager import VersionManager, VersionMetadata
from app.release.integrity_checker import IntegrityChecker, IntegrityReport
from app.release.dependency_manifest import DependencyManifest
from app.release.compatibility_checker import CompatibilityChecker, CompatibilityReport
from app.release.system_health_checker import SystemHealthChecker, HealthCheckReport
from app.release.project_auditor import ProjectAuditor, AuditReport
from app.release.integration_validator import IntegrationValidator, IntegrationValidationReport
from app.release.final_optimizer import FinalOptimizer, OptimizationReport
from app.release.license_manager import LicenseManager
from app.release.changelog_generator import ChangelogGenerator
from app.release.release_notes import ReleaseNotesGenerator
from app.release.documentation_generator import DocumentationGenerator
from app.release.release_packager import ReleasePackager, PackagingReport
from app.release.release_manager import ReleaseManager, ReleaseSummaryReport

__all__ = [
    "ReleaseUtils",
    "VersionManager",
    "VersionMetadata",
    "IntegrityChecker",
    "IntegrityReport",
    "DependencyManifest",
    "CompatibilityChecker",
    "CompatibilityReport",
    "SystemHealthChecker",
    "HealthCheckReport",
    "ProjectAuditor",
    "AuditReport",
    "IntegrationValidator",
    "IntegrationValidationReport",
    "FinalOptimizer",
    "OptimizationReport",
    "LicenseManager",
    "ChangelogGenerator",
    "ReleaseNotesGenerator",
    "DocumentationGenerator",
    "ReleasePackager",
    "PackagingReport",
    "ReleaseManager",
    "ReleaseSummaryReport",
]
