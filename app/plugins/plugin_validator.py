"""
Plugin Validator Module for Aegis Quantum AI (Task 7.7).

Defines PluginValidator and ValidationReport for pre-flight checking of plugins.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from app.plugins.plugin_registry import PluginMetadata


@dataclass
class ValidationReport:
    """Dataclass holding validation outcomes."""
    valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def add_error(self, err: str) -> None:
        self.errors.append(err)
        self.valid = False

    def add_warning(self, warn: str) -> None:
        self.warnings.append(warn)


class PluginValidator:
    """
    Validation Engine for Plugin Compatibility & Metadata Verification.
    """

    @staticmethod
    def validate_metadata(metadata: PluginMetadata) -> ValidationReport:
        """Validates plugin metadata attributes."""
        report = ValidationReport()

        if not metadata.plugin_id or not metadata.plugin_id.strip():
            report.add_error("Plugin ID cannot be empty.")
        if not metadata.name or not metadata.name.strip():
            report.add_error("Plugin name cannot be empty.")
        if not metadata.entry_point:
            report.add_error("Plugin entry_point cannot be empty.")

        return report

    @staticmethod
    def validate_directory(plugin_dir: str, metadata: PluginMetadata) -> ValidationReport:
        """Validates plugin filesystem structure."""
        report = PluginValidator.validate_metadata(metadata)

        if not os.path.exists(plugin_dir):
            report.add_error(f"Plugin directory '{plugin_dir}' does not exist.")
            return report

        entry_path = os.path.join(plugin_dir, metadata.entry_point)
        if not os.path.exists(entry_path):
            report.add_error(f"Plugin entry file '{metadata.entry_point}' not found in '{plugin_dir}'.")

        return report
