"""
Workflow Builder Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowBuilder fluent API for assembling custom workflow pipelines programmatically.
"""

import uuid
from typing import Dict, Any, List, Optional, Union

from app.workflow.workflow_state import WorkflowState, StageState, WorkflowStatus
from app.workflow.workflow_validator import WorkflowValidator


class WorkflowBuilder:
    """
    Fluent API Builder for Constructing Custom Workflow Pipelines.
    """

    def __init__(self, name: str = "CustomWorkflow"):
        self.name = name
        self.workflow_id = f"WF-{uuid.uuid4().hex[:8].upper()}"
        self._stages: Dict[str, StageState] = {}
        self._deps: Dict[str, List[str]] = {}
        self.config: Dict[str, Any] = {
            "output_dir": "results",
            "epochs": 2,
            "device": "cpu",
        }

    def set_name(self, name: str) -> "WorkflowBuilder":
        """Sets workflow title."""
        self.name = name
        return self

    def set_config(self, key: str, value: Any) -> "WorkflowBuilder":
        """Sets configuration parameter."""
        self.config[key] = value
        return self

    def add_stage(
        self,
        name: str,
        dependencies: Optional[List[str]] = None,
        max_retries: int = 3,
    ) -> "WorkflowBuilder":
        """Adds a pipeline stage to builder."""
        st = StageState(name=name, max_retries=max_retries)
        self._stages[name] = st
        self._deps[name] = dependencies or []
        return self

    def build(self) -> WorkflowState:
        """
        Validates and constructs WorkflowState object.

        Returns
        -------
        WorkflowState
            Validated workflow state object.
        """
        valid_dag, errors = WorkflowValidator.validate_stage_dag(self._deps)
        if not valid_dag:
            raise ValueError(f"Invalid workflow stage graph: {', '.join(errors)}")

        wf_state = WorkflowState(
            workflow_id=self.workflow_id,
            name=self.name,
            status=WorkflowStatus.PENDING,
            stages=dict(self._stages),
            metadata={"config": self.config, "dependencies": self._deps},
        )
        return wf_state
