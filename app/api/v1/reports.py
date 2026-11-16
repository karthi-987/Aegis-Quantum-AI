"""
Reports router — stub for future report generation and export pipeline.
"""
from fastapi import APIRouter
from app.schemas.common import APIResponse

router = APIRouter()


@router.get(
    "",
    response_model=APIResponse[None],
    summary="Reports Module",
    description="Automated report generation, templates, and export — coming in a future release.",
    tags=["Reports"]
)
async def reports_status() -> APIResponse[None]:
    """Placeholder: Reports module is not yet implemented."""
    return APIResponse(
        success=True,
        message="Reports module is reserved for future implementation.",
        data=None
    )
