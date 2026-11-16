"""
Artifact Registry Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Centralised Artifact Provenance:
Every file produced by an Aegis research pipeline (checkpoints, metrics
CSVs, HTML reports, PNG figures, JSON logs) is registered in a single
``ArtifactRegistry`` instance.  This enables:

  1. Complete artifact lineage — each record stores the producing stage,
     artifact type, timestamp, and file path.
  2. Filtering by type or stage for post-pipeline reporting.
  3. Serialisation to JSON for integration with MLflow or W&B.
  4. Cleanup of temporary or low-priority artifacts without losing the
     lineage record.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class ArtifactRecord:
    """
    Single artifact record stored in the registry.

    Attributes
    ----------
    artifact_id : str
        Unique artifact identifier (e.g. ``'checkpoint_epoch_0001'``).
    artifact_type : str
        Category label: ``'checkpoint'``, ``'report'``, ``'figure'``,
        ``'csv'``, ``'json'``, ``'html'``, ``'markdown'``, ``'log'``.
    stage : str
        Pipeline stage that produced this artifact.
    path : str
        Absolute filesystem path.
    description : str
        Human-readable description.
    size_bytes : int
        File size in bytes (-1 if file does not exist at registration time).
    registered_at : str
        UTC ISO-8601 timestamp.
    extra : Dict[str, Any]
        Arbitrary auxiliary metadata.
    """

    artifact_id: str
    artifact_type: str
    stage: str
    path: str
    description: str = ""
    size_bytes: int = -1
    registered_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts to JSON-serialisable dictionary."""
        return asdict(self)


class ArtifactRegistry:
    """
    Pipeline Artifact Registry.

    Tracks all files produced during pipeline execution, keyed by
    unique artifact IDs.

    Parameters
    ----------
    output_dir : str, default='results/pipeline/artifacts'
        Directory where the registry JSON index is persisted.
    registry_name : str, default='artifact_registry'
        Base name of the JSON registry index file.

    Examples
    --------
    >>> reg = ArtifactRegistry("results/my_exp")
    >>> reg.register("train_ckpt", "checkpoint", "training", path="/path/to/best.pt")
    >>> reg.filter_by_type("checkpoint")
    """

    def __init__(
        self,
        output_dir: str = "results/pipeline/artifacts",
        registry_name: str = "artifact_registry",
    ) -> None:
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.registry_name = registry_name
        self._records: Dict[str, ArtifactRecord] = {}

    # ── Registration ──────────────────────────────────────────────────────────

    def register(
        self,
        artifact_id: str,
        artifact_type: str,
        stage: str,
        path: str,
        description: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> ArtifactRecord:
        """
        Register a pipeline artifact.

        Parameters
        ----------
        artifact_id : str
        artifact_type : str
        stage : str
        path : str
        description : str, default=''
        extra : Optional[Dict[str, Any]]

        Returns
        -------
        ArtifactRecord
        """
        abs_path = os.path.abspath(path)
        size_bytes = os.path.getsize(abs_path) if os.path.exists(abs_path) else -1

        record = ArtifactRecord(
            artifact_id=artifact_id,
            artifact_type=artifact_type,
            stage=stage,
            path=abs_path,
            description=description,
            size_bytes=size_bytes,
            extra=extra or {},
        )
        self._records[artifact_id] = record
        return record

    def register_batch(self, artifacts: List[Dict[str, Any]]) -> List[ArtifactRecord]:
        """
        Register multiple artifacts at once.

        Parameters
        ----------
        artifacts : List[Dict[str, Any]]
            Each dict must have keys: ``artifact_id``, ``artifact_type``,
            ``stage``, ``path``.

        Returns
        -------
        List[ArtifactRecord]
        """
        return [self.register(**a) for a in artifacts]

    # ── Querying ──────────────────────────────────────────────────────────────

    def filter_by_type(self, artifact_type: str) -> List[ArtifactRecord]:
        """Return all records of a given type."""
        return [r for r in self._records.values() if r.artifact_type == artifact_type]

    def filter_by_stage(self, stage: str) -> List[ArtifactRecord]:
        """Return all records produced by a given stage."""
        return [r for r in self._records.values() if r.stage == stage]

    def get(self, artifact_id: str) -> Optional[ArtifactRecord]:
        """Return record by ID, or ``None`` if not found."""
        return self._records.get(artifact_id)

    def all_records(self) -> List[ArtifactRecord]:
        """Return all registered artifact records."""
        return list(self._records.values())

    @property
    def count(self) -> int:
        """Total number of registered artifacts."""
        return len(self._records)

    @property
    def total_size_bytes(self) -> int:
        """Total size (bytes) of all registered artifacts that exist on disk."""
        return sum(r.size_bytes for r in self._records.values() if r.size_bytes > 0)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> str:
        """
        Persist the registry to a JSON index file.

        Returns
        -------
        str
            Absolute path of the saved JSON file.
        """
        path = os.path.join(self.output_dir, f"{self.registry_name}.json")
        data = {
            "registry_name": self.registry_name,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "total_artifacts": self.count,
            "total_size_bytes": self.total_size_bytes,
            "artifacts": {k: v.to_dict() for k, v in self._records.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        return path

    def load(self, path: str) -> "ArtifactRegistry":
        """
        Load an existing artifact registry from a JSON file.

        Parameters
        ----------
        path : str

        Returns
        -------
        ArtifactRegistry
            Self, for chaining.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Registry file not found: '{path}'")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for artifact_id, record_dict in data.get("artifacts", {}).items():
            self._records[artifact_id] = ArtifactRecord(**record_dict)
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Return registry as a JSON-serialisable dictionary."""
        return {
            "total_artifacts": self.count,
            "total_size_bytes": self.total_size_bytes,
            "artifacts": {k: v.to_dict() for k, v in self._records.items()},
        }

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def cleanup_by_type(self, artifact_type: str, dry_run: bool = True) -> List[str]:
        """
        Delete files for all artifacts of a given type.

        Parameters
        ----------
        artifact_type : str
        dry_run : bool, default=True
            If ``True`` only returns files that would be deleted.

        Returns
        -------
        List[str]
            Paths of (would-be) deleted files.
        """
        targets = self.filter_by_type(artifact_type)
        deleted: List[str] = []
        for record in targets:
            if os.path.exists(record.path):
                if not dry_run:
                    os.remove(record.path)
                deleted.append(record.path)
        return deleted
