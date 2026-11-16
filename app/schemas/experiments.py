from pydantic import BaseModel, Field
from typing import Optional


class ExperimentCreateSchema(BaseModel):
    """Placeholder schema for experiment creation."""
    name: str
    description: Optional[str] = None


class ExperimentResponseSchema(BaseModel):
    """Placeholder schema for experiment detail response."""
    experiment_id: str
    name: str
    status: str = Field(default="CREATED")
