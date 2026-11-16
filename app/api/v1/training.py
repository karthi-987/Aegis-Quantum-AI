"""
Training router — stub for future AI model training pipeline.
"""
from fastapi import APIRouter
from app.schemas.common import APIResponse

router = APIRouter()


@router.get(
    "",
    response_model=APIResponse[None],
    summary="Training Module",
    description="AI model training pipeline endpoints — coming in a future release.",
    tags=["Training"]
)
async def training_status() -> APIResponse[None]:
    """Placeholder: Training module is not yet implemented."""
    return APIResponse(
        success=True,
        message="Training module is reserved for future implementation.",
        data=None
    )
