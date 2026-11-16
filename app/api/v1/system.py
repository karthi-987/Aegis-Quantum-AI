"""System router placeholder endpoints for platform-level operations."""

from fastapi import APIRouter

router = APIRouter()


@router.get(
    "",
    summary="System Information",
    description="Placeholder endpoint for future system-level operations.",
)
async def get_system_info() -> dict:
    """Return a placeholder response for system-level API integration."""
    return {
        "success": True,
        "message": "System router is ready for future platform operations.",
        "data": {
            "module": "system",
            "status": "ready",
            "features": ["configuration", "monitoring", "health", "maintenance"],
        },
    }
