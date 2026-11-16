"""
Experiment Registry Module for Aegis Quantum AI (Task 6.7 - Module 3).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Maintains persistent index of all experiments in `experiments.json`:
- Experiment ID
- Timestamp / Date
- Model Version
- Configuration
- Metrics Summary
- Artifact Paths
- Status (CREATED, RUNNING, COMPLETED, FAILED, ARCHIVED)
- Tags & Description
"""

import os
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional

from app.research.research_utils import safe_read_json, safe_write_json, ensure_dir, get_iso_timestamp


@dataclass
class ExperimentRecord:
    """Dataclass encapsulating an experiment registry entry."""

    experiment_id: str
    name: str = "Aegis_Experiment"
    date: str = field(default_factory=get_iso_timestamp)
    model_version: str = "v1.0.0"
    status: str = "CREATED"
    tags: List[str] = field(default_factory=list)
    description: str = ""
    config: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperimentRegistry:
    """
    Persistent Experiment Registry maintaining `experiments.json`.
    """

    def __init__(self, registry_file: str = "experiments/experiments.json") -> None:
        self.registry_file = os.path.abspath(registry_file)
        ensure_dir(os.path.dirname(self.registry_file))
        self.records: Dict[str, ExperimentRecord] = {}
        self.load_registry()

    def load_registry(self) -> Dict[str, ExperimentRecord]:
        """Loads `experiments.json` into memory records."""
        data = safe_read_json(self.registry_file, default={"experiments": []})
        exp_list = data.get("experiments", [])

        self.records = {}
        for item in exp_list:
            if isinstance(item, dict) and "experiment_id" in item:
                exp_id = item["experiment_id"]
                self.records[exp_id] = ExperimentRecord(**item)

        return self.records

    def save_registry(self) -> str:
        """Saves memory records to `experiments.json` file."""
        data = {
            "last_updated": get_iso_timestamp(),
            "total_experiments": len(self.records),
            "experiments": [rec.to_dict() for rec in self.records.values()],
        }
        return safe_write_json(data, self.registry_file)

    def register_experiment(self, record: ExperimentRecord) -> ExperimentRecord:
        """Registers or updates an experiment record."""
        self.records[record.experiment_id] = record
        self.save_registry()
        return record

    def get_experiment(self, experiment_id: str) -> Optional[ExperimentRecord]:
        """Retrieves experiment record by ID."""
        return self.records.get(experiment_id)

    def list_experiments(self, tag_filter: Optional[str] = None, status_filter: Optional[str] = None) -> List[ExperimentRecord]:
        """Lists registered experiments with optional tag or status filters."""
        recs = list(self.records.values())

        if status_filter:
            recs = [r for r in recs if r.status == status_filter]
        if tag_filter:
            recs = [r for r in recs if tag_filter in r.tags]

        return recs

    def update_experiment_status(self, experiment_id: str, status: str, metrics: Optional[Dict[str, Any]] = None) -> bool:
        """Updates experiment status and metrics."""
        rec = self.get_experiment(experiment_id)
        if rec:
            rec.status = status
            if metrics:
                rec.metrics.update(metrics)
            self.save_registry()
            return True
        return False
