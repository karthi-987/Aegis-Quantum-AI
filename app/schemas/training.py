from pydantic import BaseModel, Field
from typing import Dict, Any, Optional


class TrainingRequestSchema(BaseModel):
    """Placeholder schema for AI model training request."""
    dataset_id: str
    model_type: str = Field(..., description="Target AI model architecture")
    hyperparameters: Optional[Dict[str, Any]] = Field(default={})


class TrainingResponseSchema(BaseModel):
    """Placeholder schema for training job response."""
    training_id: str
    status: str = Field(default="SUBMITTED")
