from pydantic import BaseModel, Field


class ReportRequestSchema(BaseModel):
    """Placeholder schema for report generation."""
    experiment_id: str
    format: str = Field(default="pdf")


class ReportResponseSchema(BaseModel):
    """Placeholder schema for report response."""
    report_id: str
    download_url: str
