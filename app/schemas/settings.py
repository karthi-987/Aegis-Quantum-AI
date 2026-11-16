from pydantic import BaseModel, Field


class PlatformSettingsSchema(BaseModel):
    """Schema for managing system settings."""
    max_upload_size_mb: int = Field(default=100)
    enable_quantum_simulator: bool = Field(default=True)
    debug_mode: bool = Field(default=True)
