"""
Experiments router — stub for future research experiments management.
"""
from fastapi import APIRouter
from app.schemas.common import APIResponse

router = APIRouter()


@router.get(
    "",
    response_model=APIResponse[None],
    summary="Experiments Module",
    description="Research experiment creation, tracking, and management — coming in a future release.",
    tags=["Experiments"]
)
async def experiments_status() -> APIResponse[None]:
    """Placeholder: Experiments module is not yet implemented."""
    return APIResponse(
        success=True,
        message="Experiments module is reserved for future implementation.",
        data=None
    )
