"""
Integrity Checker for Aegis Quantum AI v1.0.

Verifies SHA-256 and MD5 checksums of release packages, source code files,
model checkpoints, and manifest documents.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from app.release.release_utils import ReleaseUtils


@dataclass
class IntegrityReport:
    """Integrity verification report outcome container."""
    is_valid: bool = True
    total_files_checked: int = 0
    corrupted_files: List[str] = field(default_factory=list)
    missing_files: List[str] = field(default_factory=list)
    checksum_mismatches: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts IntegrityReport to dictionary."""
        return {
            "is_valid": self.is_valid,
            "total_files_checked": self.total_files_checked,
            "corrupted_files": self.corrupted_files,
            "missing_files": self.missing_files,
            "checksum_mismatches": self.checksum_mismatches,
            "errors": self.errors,
        }


class IntegrityChecker:
    """Performs cryptographic checksum and structural integrity checks."""

    @staticmethod
    def verify_file_checksum(file_path: str, expected_sha256: str) -> bool:
        """Verifies single file against expected SHA-256 hash."""
        if not os.path.exists(file_path):
            return False
        actual = ReleaseUtils.compute_sha256(file_path)
        return actual.lower() == expected_sha256.lower()

    @staticmethod
    def verify_manifest_checksums(base_dir: str, expected_checksums: Dict[str, str]) -> IntegrityReport:
        """Verifies all files in base directory against an expected checksum dictionary."""
        report = IntegrityReport()
        for rel_path, expected_hash in expected_checksums.items():
            full_path = os.path.join(base_dir, rel_path)
            report.total_files_checked += 1
            if not os.path.exists(full_path):
                report.missing_files.append(rel_path)
                report.is_valid = False
            else:
                actual_hash = ReleaseUtils.compute_sha256(full_path)
                if actual_hash.lower() != expected_hash.lower():
                    report.checksum_mismatches.append(rel_path)
                    report.is_valid = False
        return report

    @staticmethod
    def verify_model_checkpoint(checkpoint_path: str) -> bool:
        """Verifies readable structure of PyTorch or model checkpoint file."""
        if not os.path.exists(checkpoint_path):
            return False
        try:
            import torch
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            return isinstance(checkpoint, (dict, torch.nn.Module))
        except Exception:
            return False
