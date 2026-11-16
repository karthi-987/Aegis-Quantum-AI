"""
Workflow State Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowStatus Enum, StageState, and WorkflowState dataclasses with JSON persistence.
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
import json
import os
import time
from typing import Dict, Any, Optional, List


class WorkflowStatus(str, Enum):
    """Workflow and Stage Execution Status Enum."""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    RETRYING = "RETRYING"


@dataclass
class StageState:
    """Dataclass tracking the execution state of an individual pipeline stage."""
    name: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    duration: float = 0.0
    error: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3
    output_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts StageState to dictionary."""
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StageState":
        """Creates StageState from dictionary."""
        d = dict(data)
        d["status"] = WorkflowStatus(d.get("status", WorkflowStatus.PENDING.value))
        return cls(**d)


@dataclass
class WorkflowState:
    """Dataclass tracking the overall workflow execution state."""
    workflow_id: str
    name: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    current_stage: Optional[str] = None
    stages: Dict[str, StageState] = field(default_factory=dict)
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    total_duration: float = 0.0
    error_message: Optional[str] = None
    progress_percentage: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def update_progress(self) -> float:
        """Calculates and updates total workflow progress percentage."""
        if not self.stages:
            self.progress_percentage = 0.0
            return 0.0
        completed = sum(1 for s in self.stages.values() if s.status == WorkflowStatus.COMPLETED)
        self.progress_percentage = float((completed / len(self.stages)) * 100.0)
        return self.progress_percentage

    def to_dict(self) -> Dict[str, Any]:
        """Converts WorkflowState to dictionary."""
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "status": self.status.value,
            "current_stage": self.current_stage,
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_duration": self.total_duration,
            "error_message": self.error_message,
            "progress_percentage": self.progress_percentage,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowState":
        """Creates WorkflowState from dictionary."""
        d = dict(data)
        d["status"] = WorkflowStatus(d.get("status", WorkflowStatus.PENDING.value))
        stages_raw = d.get("stages", {})
        d["stages"] = {k: StageState.from_dict(v) for k, v in stages_raw.items()}
        return cls(**d)

    def save_to_json(self, file_path: str) -> str:
        """Persists WorkflowState to local JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return file_path

    @classmethod
    def load_from_json(cls, file_path: str) -> "WorkflowState":
        """Loads WorkflowState from local JSON file."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
