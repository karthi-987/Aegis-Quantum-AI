from typing import Generic, TypeVar, Optional, Dict, Any, List
from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorDetails(BaseModel):
    """Details structure for error responses."""
    code: str = Field(..., description="Error code string")
    message: str = Field(..., description="Human-readable error message")
    details: Optional[Dict[str, Any]] = Field(default={}, description="Additional error context")


class APIResponse(BaseModel, Generic[T]):
    """Standard generic envelope for API responses."""
    success: bool = Field(default=True, description="Request execution status")
    message: Optional[str] = Field(default=None, description="Optional informational message")
    data: Optional[T] = Field(default=None, description="Response payload")
    error: Optional[ErrorDetails] = Field(default=None, description="Error payload if failed")


class HealthCheckResponse(BaseModel):
    """Health check response schema."""
    status: str = Field(example="healthy")
    project_name: str = Field(example="Aegis Quantum AI")
    version: str = Field(example="1.0.0")
    environment: str = Field(example="development")
    timestamp: str = Field(example="2026-08-03T11:24:00+00:00")
    uptime_seconds: float = Field(example=123.45)


class PaginationMetadata(BaseModel):
    """Pagination metadata schema."""
    page: int = Field(example=1)
    page_size: int = Field(example=20)
    total_items: int = Field(example=100)
    total_pages: int = Field(example=5)
