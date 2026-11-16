from pydantic import BaseModel, Field
from typing import List, Any


class PredictionRequestSchema(BaseModel):
    """Placeholder schema for inference request."""
    model_id: str
    input_data: List[Any]


class PredictionResponseSchema(BaseModel):
    """Placeholder schema for prediction results."""
    prediction_id: str
    results: List[Any]
