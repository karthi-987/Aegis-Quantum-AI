"""Response helpers for consistent API payload construction."""

from typing import Any, Optional

from app.schemas.common import APIResponse


def success_response(message: str, data: Optional[Any] = None) -> APIResponse[Any]:
    """Create a standard success response envelope."""
    return APIResponse(success=True, message=message, data=data, error=None)


def error_response(message: str, code: str = "Error", details: Optional[dict[str, Any]] = None) -> APIResponse[Any]:
    """Create a standard error response envelope."""
    return APIResponse(
        success=False,
        message=message,
        data=None,
        error={
            "code": code,
            "message": message,
            "details": details or {},
        },
    )
