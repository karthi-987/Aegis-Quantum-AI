"""
Aegis Quantum AI — Research & Reproducibility Framework (Task 6.7).

Public API surface for the research package.
"""

from app.research.experiment_manager import ExperimentManager
from app.research.experiment_tracker import ExperimentTracker, EpochMetricsRecord
from app.research.experiment_registry import ExperimentRegistry, ExperimentRecord
from app.research.metadata_collector import MetadataCollector
from app.research.environment_snapshot import EnvironmentSnapshot
from app.research.reproducibility import ReproducibilityManager
from app.research.artifact_manager import ArtifactManager
from app.research.version_manager import VersionManager, SemanticVersion
from app.research.experiment_export import ExperimentExporter
from app.research.research_utils import (
    generate_experiment_id,
    get_timestamp_str,
    get_iso_timestamp,
    format_number,
    hash_file,
    hash_directory,
    ensure_dir,
    get_disk_usage_mb,
    safe_read_json,
    safe_write_json,
    safe_read_yaml,
    safe_write_yaml,
    validate_artifact_directory,
)

__all__ = [
    "ExperimentManager",
    "ExperimentTracker",
    "EpochMetricsRecord",
    "ExperimentRegistry",
    "ExperimentRecord",
    "MetadataCollector",
    "EnvironmentSnapshot",
    "ReproducibilityManager",
    "ArtifactManager",
    "VersionManager",
    "SemanticVersion",
    "ExperimentExporter",
    "generate_experiment_id",
    "get_timestamp_str",
    "get_iso_timestamp",
    "hash_file",
    "hash_directory",
    "ensure_dir",
    "get_disk_usage_mb",
    "safe_read_json",
    "safe_write_json",
    "safe_read_yaml",
    "safe_write_yaml",
    "validate_artifact_directory",
]
