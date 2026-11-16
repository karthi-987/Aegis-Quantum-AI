"""
Analytics router — stub for future platform usage and model performance analytics.
"""
from fastapi import APIRouter
from app.schemas.common import APIResponse

router = APIRouter()


@router.get(
    "",
    response_model=APIResponse[None],
    summary="Analytics Module",
    description="Platform usage, model performance, and system analytics — coming in a future release.",
    tags=["Analytics"]
)
async def analytics_status() -> APIResponse[None]:
    """Placeholder: Analytics module is not yet implemented."""
    return APIResponse(
        success=True,
        message="Analytics module is reserved for future implementation.",
        data=None
    )
