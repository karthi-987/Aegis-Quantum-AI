"""
Aegis Quantum AI — Experiment Management & Reproducibility Framework (Tasks 5.6 + 6.3).

Public API surface for the experiments package.
"""

import os

from app.experiments.experiment_manager import ExperimentManager
from app.experiments.experiment_tracker import ExperimentTracker, EpochMetricRecord
from app.experiments.config_snapshot import ConfigurationSnapshot, ConfigSnapshot
from app.experiments.artifact_manager import ArtifactManager, ArtifactRecord
from app.experiments.metadata_collector import MetadataCollector
from app.experiments.reproducibility import ReproducibilityManager
from app.experiments.experiment_database import ExperimentDatabase
from app.experiments.experiment_report import ExperimentReportGenerator
from app.experiments.experiment_utils import (
    generate_experiment_id,
    get_utc_timestamp,
    compute_file_hash,
    compute_dict_hash,
    ensure_experiment_dir,
    ensure_dir,
    validate_experiment_dir_structure,
    safe_json_serialize,
    safe_serialize_json,
    validate_experiment_id,
    safe_load_json,
    compress_artifact_dir,
    pretty_print_metadata,
)

# Task 5.6 legacy modules
from app.experiments.run_metadata import RunMetadataCollector
from app.experiments.hyperparameter_logger import HyperparameterLogger
from app.experiments.environment_logger import EnvironmentLogger
from app.experiments.seed_manager import ReproducibilitySeedManager

# Alias
SeedManager = ReproducibilitySeedManager

__all__ = [
    # Task 6.3 classes
    "ExperimentManager",
    "ExperimentTracker",
    "EpochMetricRecord",
    "ConfigurationSnapshot",
    "ArtifactManager",
    "ArtifactRecord",
    "MetadataCollector",
    "ReproducibilityManager",
    "ExperimentDatabase",
    "ExperimentReportGenerator",
    # Task 6.3 utils
    "generate_experiment_id",
    "get_utc_timestamp",
    "compute_file_hash",
    "compute_dict_hash",
    "ensure_experiment_dir",
    "validate_experiment_dir_structure",
    "safe_json_serialize",
    # Task 5.6 classes
    "RunMetadataCollector",
    "HyperparameterLogger",
    "EnvironmentLogger",
    "ReproducibilitySeedManager",
    "SeedManager",
    # Task 5.6 aliases
    "ConfigSnapshot",
    "ensure_dir",
    "safe_serialize_json",
    "validate_experiment_id",
    "safe_load_json",
    "compress_artifact_dir",
    "pretty_print_metadata",
]

# ---------------------------------------------------------------------------
# Task 8.1 — Full Experimental Training Campaign
# ---------------------------------------------------------------------------
from app.experiments.campaign_config import CampaignConfig
from app.experiments.campaign_runner import CampaignRunner
from app.experiments.dataset_generator import CybersecurityDatasetGenerator
from app.experiments.dataset_loader import CybersecurityDatasetLoader
from app.experiments.model_presets import ModelPresetRegistry
from app.experiments.experiment_runner import (
    ExperimentResult,
    SingleExperimentRunner,
    EarlyStoppingMonitor,
)
from app.experiments.cross_validation_runner import CVResult, StratifiedKFoldRunner
from app.experiments.ablation_runner import (
    AblationResult,
    AblationStudyRunner,
    ABLATION_VARIANTS,
    create_ablation_model,
)
from app.experiments.baseline_runner import BaselineResult, BaselineModelRunner
from app.experiments.statistical_analysis import (
    CampaignStatisticalAnalyzer,
    ComparisonTestResult,
    significance_marker,
)
from app.experiments.results_aggregator import AggregatedResults, CampaignResultsAggregator
from app.experiments.latex_table_generator import LaTeXTableGenerator
from app.experiments.figure_generator import CampaignFigureGenerator
from app.experiments.campaign_report import CampaignReportGenerator

__all__ += [
    # Task 8.1 campaign modules
    "CampaignConfig",
    "CampaignRunner",
    "CybersecurityDatasetGenerator",
    "CybersecurityDatasetLoader",
    "ModelPresetRegistry",
    "ExperimentResult",
    "SingleExperimentRunner",
    "EarlyStoppingMonitor",
    "CVResult",
    "StratifiedKFoldRunner",
    "AblationResult",
    "AblationStudyRunner",
    "ABLATION_VARIANTS",
    "create_ablation_model",
    "BaselineResult",
    "BaselineModelRunner",
    "CampaignStatisticalAnalyzer",
    "ComparisonTestResult",
    "significance_marker",
    "AggregatedResults",
    "CampaignResultsAggregator",
    "LaTeXTableGenerator",
    "CampaignFigureGenerator",
    "CampaignReportGenerator",
]
