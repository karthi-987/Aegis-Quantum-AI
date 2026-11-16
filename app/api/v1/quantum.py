"""
Quantum router — stub for future quantum computing pipeline integration.
"""
from fastapi import APIRouter
from app.schemas.common import APIResponse

router = APIRouter()


@router.get(
    "",
    response_model=APIResponse[None],
    summary="Quantum Module",
    description="Quantum computing circuit and job management endpoints — coming in a future release.",
    tags=["Quantum"]
)
async def quantum_status() -> APIResponse[None]:
    """Placeholder: Quantum module is not yet implemented."""
    return APIResponse(
        success=True,
        message="Quantum module is reserved for future implementation.",
        data=None
    )
