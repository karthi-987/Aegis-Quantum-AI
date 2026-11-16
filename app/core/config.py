"""
Centralised application settings for Aegis Quantum AI.

All values are loaded from environment variables or the .env file.
Sections:
    - Application
    - Server
    - Security / CORS
    - Logging
    - Storage paths (datasets, models, experiments, reports)
    - Database (placeholder)
    - GPU (placeholder)
    - Quantum backend (placeholder)
    - Frontend
"""
from functools import lru_cache
from typing import List, Union
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Pydantic BaseSettings class for Aegis Quantum AI.
    All fields can be overridden via environment variables or .env file.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True
    )

    # ── Application ──────────────────────────────────────────────────────────
    PROJECT_NAME: str = Field(default="Aegis Quantum AI", description="Platform display name")
    PROJECT_DESCRIPTION: str = Field(
        default=(
            "Aegis Quantum AI: A Hybrid Quantum-Classical Cyber Threat Intelligence "
            "Platform Using Transformer Networks — Research Edition v1.0"
        ),
        description="Full project description"
    )
    VERSION: str = Field(default="1.0.0", description="Application version")
    API_V1_STR: str = Field(default="/api/v1", description="API v1 URL prefix")
    ENVIRONMENT: str = Field(
        default="development",
        description="Runtime environment: development | staging | production"
    )
    DEBUG: bool = Field(default=True, description="Enable debug mode")

    # ── Server ───────────────────────────────────────────────────────────────
    HOST: str = Field(default="0.0.0.0", description="Bind host")
    PORT: int = Field(default=8000, description="Bind port")

    # ── Security & CORS ──────────────────────────────────────────────────────
    SECRET_KEY: str = Field(
        default="aegis-quantum-ai-super-secret-development-key-change-in-production",
        description="Application secret key — MUST be changed in production"
    )
    CORS_ORIGINS: Union[List[str], str] = Field(
        default=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000"
        ],
        description="Permitted CORS origins"
    )
    ALLOWED_HOSTS: Union[List[str], str] = Field(
        default=["*"],
        description="Permitted host headers"
    )
    FRONTEND_URL: str = Field(
        default="http://localhost:3000",
        description="Frontend application base URL"
    )

    # ── Logging ──────────────────────────────────────────────────────────────
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging verbosity: DEBUG | INFO | WARNING | ERROR | CRITICAL"
    )
    LOG_DIR: str = Field(default="logs", description="Directory for log file output")
    LOG_FILE: str = Field(default="aegis.log", description="Application log filename")
    LOG_ERROR_FILE: str = Field(default="aegis_errors.log", description="Error-only log filename")
    LOG_MAX_BYTES: int = Field(default=10_485_760, description="Max log file size before rotation (10 MB)")
    LOG_BACKUP_COUNT: int = Field(default=5, description="Number of rotated log backups to keep")

    # ── Storage — Datasets ───────────────────────────────────────────────────
    STORAGE_BASE_DIR: str = Field(default="datasets", description="Root storage workspace")
    DATASET_RAW_DIR: str = Field(default="datasets/raw", description="Raw uploaded dataset files")
    DATASET_METADATA_DIR: str = Field(default="datasets/metadata", description="Dataset metadata JSON files")
    DATASET_PROCESSED_DIR: str = Field(default="datasets/processed", description="Preprocessed dataset artifacts")
    DATASET_TEMP_DIR: str = Field(default="datasets/temp", description="Temporary processing scratch space")
    MAX_UPLOAD_SIZE_MB: int = Field(default=100, description="Maximum CSV upload size in MB")

    # ── Storage — Models ─────────────────────────────────────────────────────
    MODEL_DIR: str = Field(default="models", description="Root directory for trained model artifacts")
    MODEL_CHECKPOINT_DIR: str = Field(default="models/checkpoints", description="Model checkpoint files")
    MODEL_EXPORT_DIR: str = Field(default="models/exports", description="Exported / production-ready models")

    # ── Storage — Experiments ────────────────────────────────────────────────
    EXPERIMENT_DIR: str = Field(default="experiments", description="Root experiment tracking directory")
    EXPERIMENT_RUNS_DIR: str = Field(default="experiments/runs", description="Individual experiment run artefacts")
    EXPERIMENT_METRICS_DIR: str = Field(
        default="experiments/metrics", description="Metrics and evaluation results"
    )

    # ── Storage — Reports ────────────────────────────────────────────────────
    REPORT_DIR: str = Field(default="reports", description="Root report output directory")
    REPORT_PDF_DIR: str = Field(default="reports/pdf", description="Generated PDF reports")
    REPORT_HTML_DIR: str = Field(default="reports/html", description="Generated HTML reports")

    # ── Database (placeholder — ready for SQLAlchemy/async integration) ──────
    DATABASE_URL: str = Field(
        default="sqlite:///./aegis_quantum.db",
        description="Database connection URL (SQLite for dev, PostgreSQL for production)"
    )
    DATABASE_POOL_SIZE: int = Field(default=5, description="Connection pool size")
    DATABASE_MAX_OVERFLOW: int = Field(default=10, description="Maximum pool overflow connections")
    DATABASE_ECHO: bool = Field(default=False, description="Enable SQLAlchemy query logging")

    # ── GPU Configuration (placeholder) ─────────────────────────────────────
    GPU_ENABLED: bool = Field(default=False, description="Enable GPU acceleration for model training")
    GPU_DEVICE_ID: int = Field(default=0, description="Target CUDA GPU device index")
    GPU_MEMORY_FRACTION: float = Field(
        default=0.8, description="GPU memory fraction to allocate (0.0–1.0)"
    )

    # ── Quantum Backend (placeholder) ────────────────────────────────────────
    QUANTUM_BACKEND: str = Field(
        default="simulator",
        description="Quantum backend: 'simulator' | 'ibm_quantum' | 'pennylane'"
    )
    QUANTUM_API_TOKEN: str = Field(
        default="",
        description="IBM Quantum or cloud quantum provider API token (leave empty for simulator)"
    )
    QUANTUM_MAX_QUBITS: int = Field(default=20, description="Maximum number of qubits for quantum circuits")
    QUANTUM_SHOTS: int = Field(default=1024, description="Number of quantum measurement shots per circuit")

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        """Parses CORS_ORIGINS from a comma-separated string or JSON array string."""
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                import json
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [i.strip() for i in v.split(",") if i.strip()]
        elif isinstance(v, list):
            return v
        return ["*"]


@lru_cache()
def get_settings() -> Settings:
    """
    Returns a cached singleton Settings instance.
    Uses functools.lru_cache so the .env file is only parsed once per process.
    """
    return Settings()
