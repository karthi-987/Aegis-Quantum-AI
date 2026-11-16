from pydantic import BaseModel, Field
from typing import Dict, Any


class AnalyticsQuerySchema(BaseModel):
    """Placeholder schema for platform analytics queries."""
    metric_type: str = Field(..., description="e.g. system_usage, model_performance")


class AnalyticsResponseSchema(BaseModel):
    """Placeholder schema for analytics output."""
    metric_type: str
    metrics: Dict[str, Any]
