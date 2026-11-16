"""
Workflow Validator Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowValidator for pre-flight validation of datasets, configs, dependencies, and DAG validity.
"""

import os
import sys
from typing import Dict, Any, List, Tuple
import torch

from app.workflow.workflow_utils import WorkflowUtils


class WorkflowValidator:
    """
    Pre-Flight Configuration & Subsystem Dependency Validator.
    """

    @staticmethod
    def validate_workflow_config(config: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validates workflow configuration dictionary.

        Returns
        -------
        Tuple[bool, List[str]]
            (is_valid, list_of_validation_errors)
        """
        errors = []
        if not isinstance(config, dict):
            return False, ["Workflow configuration must be a dictionary."]

        # Check Output Path Write Permissions
        output_dir = config.get("output_dir", "results")
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as exc:
            errors.append(f"Output directory '{output_dir}' is not writable: {exc}")

        # Validate Device Execution Mode
        device = config.get("device", "cpu").lower()
        if "cuda" in device and not torch.cuda.is_available():
            errors.append("CUDA requested in configuration but CUDA GPU is not available.")

        # Validate Dataset File if specified
        dataset_path = config.get("dataset_path")
        if dataset_path and not os.path.exists(dataset_path):
            errors.append(f"Specified dataset_path '{dataset_path}' does not exist.")

        return len(errors) == 0, errors

    @staticmethod
    def validate_stage_dag(stages_map: Dict[str, List[str]]) -> Tuple[bool, List[str]]:
        """Validates stage dependency graph for missing dependencies or cyclic deadlocks."""
        errors = []
        all_stages = set(stages_map.keys())

        for stage_name, deps in stages_map.items():
            for dep in deps:
                if dep not in all_stages:
                    errors.append(f"Stage '{stage_name}' depends on unknown stage '{dep}'.")

        sorted_nodes, has_cycle = WorkflowUtils.topological_sort_dag(stages_map)
        if has_cycle:
            errors.append("Cyclic dependency detected in workflow stage graph.")

        return len(errors) == 0, errors
