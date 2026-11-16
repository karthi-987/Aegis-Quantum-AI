"""
Health check router — monitors system liveness and readiness.
"""
import time
from datetime import datetime, timezone
from fastapi import APIRouter
from app.core.config import get_settings
from app.schemas.common import HealthCheckResponse

router = APIRouter()
settings = get_settings()

# Record app startup time for uptime calculation
_startup_time = time.time()


@router.get(
    "/health",
    response_model=HealthCheckResponse,
    summary="Platform Health Check",
    description=(
        "Returns current health status of the Aegis Quantum AI platform, "
        "including version, environment, and uptime in seconds."
    ),
    tags=["Health"]
)
async def health_check() -> HealthCheckResponse:
    """
    Health check endpoint verifying the API is live and responsive.
    Used by load balancers, monitoring tools, and CI/CD pipelines.
    """
    return HealthCheckResponse(
        status="healthy",
        project_name=settings.PROJECT_NAME,
        version=settings.VERSION,
        environment=settings.ENVIRONMENT,
        timestamp=datetime.now(timezone.utc).isoformat(),
        uptime_seconds=round(time.time() - _startup_time, 2)
    )
