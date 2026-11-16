"""
Version Manager for Aegis Quantum AI v1.0.

Manages semantic versioning (Major.Minor.Patch), build numbers, git commit tags,
and release metadata generation.
"""

import os
import json
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, Optional


@dataclass
class VersionMetadata:
    """Semantic version metadata container."""
    major: int = 1
    minor: int = 0
    patch: int = 0
    build_number: int = 100
    release_type: str = "GA"  # GA, RC, Alpha, Beta
    version_string: str = "1.0.0"
    tag: str = "v1.0.0"
    release_date: str = "2026-08-05"
    commit_hash: str = "aegis-v1.0.0-release"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts VersionMetadata to dictionary."""
        return asdict(self)


class VersionManager:
    """Manages application semantic versioning and build tagging."""

    def __init__(self, major: int = 1, minor: int = 0, patch: int = 0, build_number: int = 100):
        self.major = major
        self.minor = minor
        self.patch = patch
        self.build_number = build_number
        self.release_type = "GA"

    @property
    def version_string(self) -> str:
        """Returns standard semver string X.Y.Z."""
        return f"{self.major}.{self.minor}.{self.patch}"

    @property
    def full_version_string(self) -> str:
        """Returns detailed semver string X.Y.Z-build."""
        return f"{self.version_string}-{self.release_type}.{self.build_number}"

    def get_metadata(self) -> VersionMetadata:
        """Constructs and returns VersionMetadata instance."""
        return VersionMetadata(
            major=self.major,
            minor=self.minor,
            patch=self.patch,
            build_number=self.build_number,
            release_type=self.release_type,
            version_string=self.version_string,
            tag=f"v{self.version_string}",
        )

    def bump_patch(self) -> str:
        """Bumps patch version X.Y.Z+1."""
        self.patch += 1
        self.build_number += 1
        return self.version_string

    def bump_minor(self) -> str:
        """Bumps minor version X.Y+1.0."""
        self.minor += 1
        self.patch = 0
        self.build_number += 1
        return self.version_string

    def bump_major(self) -> str:
        """Bumps major version X+1.0.0."""
        self.major += 1
        self.minor = 0
        self.patch = 0
        self.build_number += 1
        return self.version_string

    def save_version_file(self, file_path: str) -> str:
        """Saves current version metadata to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        data = self.get_metadata().to_dict()
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return file_path
