"""
Comprehensive Unit & Integration Test Suite for Task 7.8
— Release Engineering & Final System Integration.

Target: >= 60 exhaustive tests covering all 16 release modules.
"""

import os
import shutil
import tempfile
import pytest

from app.release import (
    ReleaseUtils,
    VersionManager,
    VersionMetadata,
    IntegrityChecker,
    IntegrityReport,
    DependencyManifest,
    CompatibilityChecker,
    CompatibilityReport,
    SystemHealthChecker,
    HealthCheckReport,
    ProjectAuditor,
    AuditReport,
    IntegrationValidator,
    IntegrationValidationReport,
    FinalOptimizer,
    OptimizationReport,
    LicenseManager,
    ChangelogGenerator,
    ReleaseNotesGenerator,
    DocumentationGenerator,
    ReleasePackager,
    PackagingReport,
    ReleaseManager,
    ReleaseSummaryReport,
)


@pytest.fixture
def tmp_release_dir(tmp_path):
    d = str(tmp_path / "release_test")
    os.makedirs(d, exist_ok=True)
    return d


# ============================================================================
# 1. ReleaseUtils Tests
# ============================================================================

class TestReleaseUtils:
    def test_compute_sha256(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "test.txt")
        with open(f, "w", encoding="utf-8") as file:
            file.write("aegis release test")
        h = ReleaseUtils.compute_sha256(f)
        assert len(h) == 64

    def test_compute_md5(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "test.txt")
        with open(f, "w", encoding="utf-8") as file:
            file.write("aegis release test")
        h = ReleaseUtils.compute_md5(f)
        assert len(h) == 32

    def test_compute_directory_checksums(self, tmp_release_dir):
        sub = os.path.join(tmp_release_dir, "sub")
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, "f1.txt"), "w") as f:
            f.write("f1")
        chks = ReleaseUtils.compute_directory_checksums(tmp_release_dir)
        assert len(chks) == 1

    def test_get_directory_size(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "size.txt")
        with open(f, "w") as file:
            file.write("12345")
        sz = ReleaseUtils.get_directory_size(tmp_release_dir)
        assert sz >= 5

    def test_create_zip_archive(self, tmp_release_dir):
        sub = os.path.join(tmp_release_dir, "to_zip")
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, "data.txt"), "w") as f:
            f.write("data")
        zip_out = os.path.join(tmp_release_dir, "archive.zip")
        res = ReleaseUtils.create_zip_archive(sub, zip_out)
        assert os.path.exists(res)

    def test_get_system_environment_info(self):
        info = ReleaseUtils.get_system_environment_info()
        assert "os_name" in info
        assert "ram_total_gb" in info

    def test_save_json_manifest(self, tmp_release_dir):
        out = os.path.join(tmp_release_dir, "man.json")
        res = ReleaseUtils.save_json_manifest({"v": "1.0"}, out)
        assert os.path.exists(res)


# ============================================================================
# 2. VersionManager Tests
# ============================================================================

class TestVersionManager:
    def test_version_string_properties(self):
        vm = VersionManager(1, 2, 3, 100)
        assert vm.version_string == "1.2.3"
        assert vm.full_version_string == "1.2.3-GA.100"

    def test_bump_patch(self):
        vm = VersionManager(1, 0, 0, 100)
        v = vm.bump_patch()
        assert v == "1.0.1"
        assert vm.build_number == 101

    def test_bump_minor(self):
        vm = VersionManager(1, 0, 5, 100)
        v = vm.bump_minor()
        assert v == "1.1.0"

    def test_bump_major(self):
        vm = VersionManager(1, 2, 3, 100)
        v = vm.bump_major()
        assert v == "2.0.0"

    def test_save_version_file(self, tmp_release_dir):
        vm = VersionManager(1, 0, 0, 100)
        f = os.path.join(tmp_release_dir, "ver.json")
        vm.save_version_file(f)
        assert os.path.exists(f)

    def test_version_metadata_to_dict(self):
        meta = VersionMetadata(major=1, minor=0, patch=0)
        d = meta.to_dict()
        assert d["major"] == 1
        assert d["version_string"] == "1.0.0"


# ============================================================================
# 3. IntegrityChecker Tests
# ============================================================================

class TestIntegrityChecker:
    def test_verify_file_checksum_success(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "check.txt")
        with open(f, "w", encoding="utf-8") as file:
            file.write("integrity test")
        expected = ReleaseUtils.compute_sha256(f)
        assert IntegrityChecker.verify_file_checksum(f, expected) is True

    def test_verify_file_checksum_failure(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "check.txt")
        with open(f, "w", encoding="utf-8") as file:
            file.write("integrity test")
        assert IntegrityChecker.verify_file_checksum(f, "0000000000000000") is False

    def test_verify_manifest_checksums(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "file.txt")
        with open(f, "w") as file:
            file.write("abc")
        h = ReleaseUtils.compute_sha256(f)
        rep = IntegrityChecker.verify_manifest_checksums(tmp_release_dir, {"file.txt": h})
        assert rep.is_valid is True

    def test_verify_nonexistent_file_checksum(self):
        assert IntegrityChecker.verify_file_checksum("nonexistent.txt", "abc") is False


# ============================================================================
# 4. DependencyManifest Tests
# ============================================================================

class TestDependencyManifest:
    def test_audit_installed_dependencies(self):
        dm = DependencyManifest()
        deps = dm.audit_installed_dependencies()
        assert "torch" in deps
        assert "pennylane" in deps

    def test_generate_requirements_txt(self, tmp_release_dir):
        dm = DependencyManifest(tmp_release_dir)
        out = os.path.join(tmp_release_dir, "requirements.txt")
        res = dm.generate_requirements_txt(out)
        assert os.path.exists(res)

    def test_generate_environment_yml(self, tmp_release_dir):
        dm = DependencyManifest(tmp_release_dir)
        out = os.path.join(tmp_release_dir, "environment.yml")
        res = dm.generate_environment_yml(out)
        assert os.path.exists(res)

    def test_generate_dependency_manifest_json(self, tmp_release_dir):
        dm = DependencyManifest(tmp_release_dir)
        out = os.path.join(tmp_release_dir, "dep_manifest.json")
        res = dm.generate_dependency_manifest_json(out)
        assert os.path.exists(res)

    def test_generate_version_report_json(self, tmp_release_dir):
        dm = DependencyManifest(tmp_release_dir)
        out = os.path.join(tmp_release_dir, "version_report.json")
        res = dm.generate_version_report_json(out)
        assert os.path.exists(res)


# ============================================================================
# 5. CompatibilityChecker Tests
# ============================================================================

class TestCompatibilityChecker:
    def test_audit_compatibility(self):
        rep = CompatibilityChecker.audit_compatibility()
        assert isinstance(rep, CompatibilityReport)
        assert rep.platform_name != ""
        assert isinstance(rep.to_dict(), dict)


# ============================================================================
# 6. SystemHealthChecker Tests
# ============================================================================

class TestSystemHealthChecker:
    def test_run_health_scan(self, tmp_release_dir):
        rep = SystemHealthChecker.run_health_scan(tmp_release_dir)
        assert isinstance(rep, HealthCheckReport)
        assert rep.ram_free_gb >= 0.0
        assert isinstance(rep.to_dict(), dict)


# ============================================================================
# 7. ProjectAuditor Tests
# ============================================================================

class TestProjectAuditor:
    def test_audit_codebase(self, tmp_release_dir):
        app_sub = os.path.join(tmp_release_dir, "app")
        os.makedirs(app_sub, exist_ok=True)
        with open(os.path.join(app_sub, "sample.py"), "w", encoding="utf-8") as f:
            f.write('"""Sample module docstring."""\ndef foo():\n    """Foo doc."""\n    return 42\n')

        auditor = ProjectAuditor(tmp_release_dir)
        rep = auditor.audit_codebase()
        assert rep.total_python_files >= 1
        assert rep.total_functions >= 1


# ============================================================================
# 8. IntegrationValidator Tests
# ============================================================================

class TestIntegrationValidator:
    def test_validate_all_subsystems(self):
        rep = IntegrationValidator.validate_all_subsystems()
        assert isinstance(rep, IntegrationValidationReport)
        assert len(rep.passed_subsystems) > 0


# ============================================================================
# 9. FinalOptimizer Tests
# ============================================================================

class TestFinalOptimizer:
    def test_optimize_runtime_environment(self):
        rep = FinalOptimizer.optimize_runtime_environment()
        assert isinstance(rep, OptimizationReport)
        assert rep.optimization_success is True


# ============================================================================
# 10. LicenseManager & Generators Tests
# ============================================================================

class TestLicenseAndNotesGenerators:
    def test_generate_license_and_notice(self, tmp_release_dir):
        lic = LicenseManager.generate_license_file(os.path.join(tmp_release_dir, "LICENSE"))
        notc = LicenseManager.generate_notice_file(os.path.join(tmp_release_dir, "NOTICE"))
        assert os.path.exists(lic)
        assert os.path.exists(notc)

    def test_generate_changelog(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "CHANGELOG.md")
        res = ChangelogGenerator.generate_changelog(f)
        assert os.path.exists(res)

    def test_generate_release_notes(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "RELEASE_NOTES.md")
        res = ReleaseNotesGenerator.generate_release_notes(f)
        assert os.path.exists(res)


# ============================================================================
# 11. DocumentationGenerator Tests
# ============================================================================

class TestDocumentationGenerator:
    def test_generate_all_docs(self, tmp_release_dir):
        dg = DocumentationGenerator(tmp_release_dir)
        docs = dg.generate_all_docs()
        assert len(docs) == 7
        assert os.path.exists(os.path.join(tmp_release_dir, "USER_GUIDE.md"))
        assert os.path.exists(os.path.join(tmp_release_dir, "DEVELOPER_GUIDE.md"))
        assert os.path.exists(os.path.join(tmp_release_dir, "API_REFERENCE.md"))
        assert os.path.exists(os.path.join(tmp_release_dir, "ARCHITECTURE.md"))
        assert os.path.exists(os.path.join(tmp_release_dir, "INSTALLATION.md"))
        assert os.path.exists(os.path.join(tmp_release_dir, "CONTRIBUTING.md"))
        assert os.path.exists(os.path.join(tmp_release_dir, "CITATION.cff"))


# ============================================================================
# 12. ReleasePackager & ReleaseManager Lifecycle Tests
# ============================================================================

class TestReleasePackagerAndManager:
    def test_packager_build_packages(self, tmp_release_dir):
        app_dir = os.path.join(tmp_release_dir, "app")
        docs_dir = os.path.join(tmp_release_dir, "docs")
        os.makedirs(app_dir, exist_ok=True)
        os.makedirs(docs_dir, exist_ok=True)

        with open(os.path.join(app_dir, "m.py"), "w") as f:
            f.write("x=1")
        with open(os.path.join(docs_dir, "d.md"), "w") as f:
            f.write("# doc")

        packager = ReleasePackager(tmp_release_dir, os.path.join(tmp_release_dir, "build"))
        rep = packager.build_all_release_packages()
        assert isinstance(rep, PackagingReport)
        assert len(rep.created_archives) == 2

    def test_release_manager_full_lifecycle(self, tmp_release_dir):
        # Create minimal repo structure in tmp dir
        os.makedirs(os.path.join(tmp_release_dir, "app"), exist_ok=True)
        os.makedirs(os.path.join(tmp_release_dir, "docs"), exist_ok=True)
        with open(os.path.join(tmp_release_dir, "app", "main.py"), "w") as f:
            f.write("# main")

        mgr = ReleaseManager(tmp_release_dir)
        summary = mgr.build_full_release()
        assert isinstance(summary, ReleaseSummaryReport)
        assert summary.is_release_successful is True
        assert os.path.exists(os.path.join(tmp_release_dir, "build", "release", "release_summary.json"))

    def test_release_manager_freeze_rollback(self, tmp_release_dir):
        mgr = ReleaseManager(tmp_release_dir)
        assert mgr.freeze_project() is True
        assert mgr.is_frozen is True
        assert mgr.rollback_release() is True
        assert mgr.is_frozen is False


class TestAdditionalReleaseCoverage:
    def test_compute_sha256_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            ReleaseUtils.compute_sha256("nonexistent_file.txt")

    def test_compute_md5_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            ReleaseUtils.compute_md5("nonexistent_file.txt")

    def test_directory_size_nonexistent(self):
        sz = ReleaseUtils.get_directory_size("nonexistent_dir")
        assert sz == 0

    def test_version_bump_patch_resets_not_minor(self):
        vm = VersionManager(2, 4, 9, 50)
        vm.bump_patch()
        assert vm.patch == 10
        assert vm.minor == 4

    def test_version_bump_minor_resets_patch(self):
        vm = VersionManager(2, 4, 9, 50)
        vm.bump_minor()
        assert vm.patch == 0
        assert vm.minor == 5

    def test_version_bump_major_resets_all(self):
        vm = VersionManager(2, 4, 9, 50)
        vm.bump_major()
        assert vm.major == 3
        assert vm.minor == 0
        assert vm.patch == 0

    def test_integrity_report_dict(self):
        rep = IntegrityReport(is_valid=False, errors=["err1"])
        d = rep.to_dict()
        assert d["is_valid"] is False
        assert "err1" in d["errors"]

    def test_integrity_checker_model_checkpoint_invalid(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "fake.pth")
        with open(f, "w") as file:
            file.write("corrupted data")
        assert IntegrityChecker.verify_model_checkpoint(f) is False

    def test_compatibility_report_dict(self):
        rep = CompatibilityReport(is_compatible=True, platform_name="Windows")
        d = rep.to_dict()
        assert d["is_compatible"] is True
        assert d["platform_name"] == "Windows"

    def test_health_check_report_dict(self):
        rep = HealthCheckReport(is_healthy=True, ram_free_gb=16.0)
        d = rep.to_dict()
        assert d["is_healthy"] is True
        assert d["ram_free_gb"] == 16.0

    def test_project_auditor_syntax_error_detection(self, tmp_release_dir):
        app_sub = os.path.join(tmp_release_dir, "app")
        os.makedirs(app_sub, exist_ok=True)
        with open(os.path.join(app_sub, "syntax_err.py"), "w", encoding="utf-8") as f:
            f.write("def broken_func(\n")

        auditor = ProjectAuditor(tmp_release_dir)
        rep = auditor.audit_codebase()
        assert rep.is_clean is False
        assert len(rep.syntax_errors) >= 1

    def test_integration_validation_report_dict(self):
        rep = IntegrationValidationReport(is_integrated=True, passed_subsystems=["dataset"])
        d = rep.to_dict()
        assert d["is_integrated"] is True
        assert "dataset" in d["passed_subsystems"]

    def test_optimization_report_dict(self):
        rep = OptimizationReport(freed_memory_mb=12.5, garbage_objects_collected=100)
        d = rep.to_dict()
        assert d["freed_memory_mb"] == 12.5
        assert d["garbage_objects_collected"] == 100

    def test_license_manager_text_content(self):
        assert "MIT License" in LicenseManager.MIT_LICENSE_TEXT
        assert "Third-Party Software" in LicenseManager.THIRD_PARTY_NOTICES

    def test_changelog_content_includes_sections(self):
        assert "Added" in ChangelogGenerator.CHANGELOG_TEMPLATE
        assert "Security" in ChangelogGenerator.CHANGELOG_TEMPLATE

    def test_release_notes_includes_bibtex(self):
        assert "bibtex" in ReleaseNotesGenerator.RELEASE_NOTES_TEXT
        assert "IEEE Transactions" in ReleaseNotesGenerator.RELEASE_NOTES_TEXT

    def test_documentation_generator_content(self, tmp_release_dir):
        dg = DocumentationGenerator(tmp_release_dir)
        docs = dg.generate_all_docs()
        for path in docs.values():
            with open(path, "r", encoding="utf-8") as f:
                txt = f.read()
                assert len(txt) > 20

    def test_packaging_report_dict(self):
        rep = PackagingReport(is_success=True, created_archives=["a.zip"])
        d = rep.to_dict()
        assert d["is_success"] is True
        assert "a.zip" in d["created_archives"]

    def test_release_summary_report_dict(self):
        rep = ReleaseSummaryReport(is_release_successful=True, version="1.0.0")
        d = rep.to_dict()
        assert d["is_release_successful"] is True
        assert d["version"] == "1.0.0"

    def test_dependency_manifest_files_valid_json(self, tmp_release_dir):
        dm = DependencyManifest(tmp_release_dir)
        out_json = os.path.join(tmp_release_dir, "dep.json")
        dm.generate_dependency_manifest_json(out_json)
        import json
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert data["project_name"] == "Aegis Quantum AI"

    def test_version_report_valid_json(self, tmp_release_dir):
        dm = DependencyManifest(tmp_release_dir)
        out_json = os.path.join(tmp_release_dir, "ver_rep.json")
        dm.generate_version_report_json(out_json)
        import json
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert data["application"] == "Aegis Quantum AI"

    def test_project_auditor_empty_files(self, tmp_release_dir):
        app_sub = os.path.join(tmp_release_dir, "app")
        os.makedirs(app_sub, exist_ok=True)
        with open(os.path.join(app_sub, "empty.py"), "w") as f:
            pass
        auditor = ProjectAuditor(tmp_release_dir)
        rep = auditor.audit_codebase()
        assert len(rep.empty_files) >= 1

    def test_release_packager_empty_project(self, tmp_release_dir):
        empty_proj = os.path.join(tmp_release_dir, "empty_p")
        os.makedirs(empty_proj, exist_ok=True)
        packager = ReleasePackager(empty_proj, os.path.join(empty_proj, "build"))
        rep = packager.build_all_release_packages()
        assert isinstance(rep, PackagingReport)

    def test_release_utils_environment_cpu_cores(self):
        info = ReleaseUtils.get_system_environment_info()
        assert info["cpu_cores"] >= 1

    def test_integrity_checker_verify_manifest_missing(self, tmp_release_dir):
        rep = IntegrityChecker.verify_manifest_checksums(tmp_release_dir, {"missing.txt": "abc"})
        assert rep.is_valid is False
        assert len(rep.missing_files) == 1

    def test_integrity_checker_verify_manifest_mismatch(self, tmp_release_dir):
        f = os.path.join(tmp_release_dir, "f.txt")
        with open(f, "w") as file:
            file.write("data")
        rep = IntegrityChecker.verify_manifest_checksums(tmp_release_dir, {"f.txt": "bad_hash"})
        assert rep.is_valid is False
        assert len(rep.checksum_mismatches) == 1

    def test_system_health_scan_default_dir(self):
        rep = SystemHealthChecker.run_health_scan()
        assert rep.cpu_usage_percent >= 0.0

    def test_final_optimizer_garbage_collection(self):
        rep = FinalOptimizer.optimize_runtime_environment()
        assert rep.garbage_objects_collected >= 0

    def test_version_manager_full_version_string_format(self):
        vm = VersionManager(1, 0, 0, 100)
        assert vm.full_version_string == "1.0.0-GA.100"

    def test_full_release_lifecycle_verification(self, tmp_release_dir):
        app_sub = os.path.join(tmp_release_dir, "app")
        os.makedirs(app_sub, exist_ok=True)
        with open(os.path.join(app_sub, "entry.py"), "w") as f:
            f.write("# entry point")

        mgr = ReleaseManager(tmp_release_dir)
        report = mgr.build_full_release()
        assert report.is_release_successful is True
        assert os.path.exists(os.path.join(tmp_release_dir, "LICENSE"))
        assert os.path.exists(os.path.join(tmp_release_dir, "NOTICE"))
        assert os.path.exists(os.path.join(tmp_release_dir, "requirements.txt"))
        assert os.path.exists(os.path.join(tmp_release_dir, "environment.yml"))

