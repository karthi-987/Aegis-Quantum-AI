"""
Settings router — stub for future platform configuration management.
"""
from fastapi import APIRouter
from app.schemas.common import APIResponse

router = APIRouter()


@router.get(
    "",
    response_model=APIResponse[None],
    summary="Settings Module",
    description="Platform configuration and system settings management — coming in a future release.",
    tags=["Settings"]
)
async def settings_status() -> APIResponse[None]:
    """Placeholder: Settings module is not yet implemented."""
    return APIResponse(
        success=True,
        message="Settings module is reserved for future implementation.",
        data=None
    )
