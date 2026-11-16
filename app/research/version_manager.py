"""
Version Manager Module for Aegis Quantum AI (Task 6.7 - Module 8).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Provides semantic versioning (v1.0.0, v1.1.0, v2.0.0) across all research components:
- dataset version
- model version
- training version
- evaluation version
- benchmark version
- publication version
"""

import re
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional


@dataclass
class SemanticVersion:
    """Semantic version representation (MAJOR.MINOR.PATCH)."""

    major: int = 1
    minor: int = 0
    patch: int = 0

    def bump_major(self) -> None:
        self.major += 1
        self.minor = 0
        self.patch = 0

    def bump_minor(self) -> None:
        self.minor += 1
        self.patch = 0

    def bump_patch(self) -> None:
        self.patch += 1

    def to_string(self) -> str:
        return f"v{self.major}.{self.minor}.{self.patch}"

    @classmethod
    def parse(cls, version_str: str) -> "SemanticVersion":
        clean = version_str.lstrip("v").strip()
        parts = clean.split(".")
        try:
            maj = int(parts[0]) if len(parts) > 0 else 1
            min_ = int(parts[1]) if len(parts) > 1 else 0
            pat = int(parts[2]) if len(parts) > 2 else 0
            return cls(major=maj, minor=min_, patch=pat)
        except Exception:
            return cls(major=1, minor=0, patch=0)


class VersionManager:
    """
    Component Version Manager for reproducible research.
    """

    def __init__(
        self,
        dataset_version: str = "v1.0.0",
        model_version: str = "v1.0.0",
        training_version: str = "v1.0.0",
        evaluation_version: str = "v1.0.0",
        benchmark_version: str = "v1.0.0",
        publication_version: str = "v1.0.0",
    ) -> None:
        self.versions = {
            "dataset_version": dataset_version,
            "model_version": model_version,
            "training_version": training_version,
            "evaluation_version": evaluation_version,
            "benchmark_version": benchmark_version,
            "publication_version": publication_version,
        }

    def get_version(self, component: str) -> str:
        """Retrieves semantic version string for component."""
        key = f"{component}_version" if not component.endswith("_version") else component
        return self.versions.get(key, "v1.0.0")

    def set_version(self, component: str, version_str: str) -> str:
        """Sets semantic version string for component."""
        key = f"{component}_version" if not component.endswith("_version") else component
        parsed = SemanticVersion.parse(version_str)
        self.versions[key] = parsed.to_string()
        return self.versions[key]

    def bump_component_version(self, component: str, level: str = "patch") -> str:
        """Bumps semantic version for component (major, minor, patch)."""
        current_str = self.get_version(component)
        sem = SemanticVersion.parse(current_str)

        if level == "major":
            sem.bump_major()
        elif level == "minor":
            sem.bump_minor()
        else:
            sem.bump_patch()

        key = f"{component}_version" if not component.endswith("_version") else component
        self.versions[key] = sem.to_string()
        return self.versions[key]

    def get_all_versions(self) -> Dict[str, str]:
        """Returns all component version strings dictionary."""
        return self.versions.copy()
