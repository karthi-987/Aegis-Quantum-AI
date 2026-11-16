"""
Dependency injection module for Aegis Quantum AI.

Provides reusable FastAPI dependencies for:
- Application settings
- Logger instance
- Pagination query parameters
- Authentication placeholder (future JWT/OAuth2)
- Database session placeholder (future SQLAlchemy async session)
"""
import logging
from typing import AsyncGenerator, Optional
from fastapi import Query, Header, HTTPException, status

from app.core.config import Settings, get_settings


# ── Settings Dependency ──────────────────────────────────────────────────────

def get_app_settings() -> Settings:
    """
    Injects the cached application Settings instance into any endpoint.

    Usage:
        @router.get("/")
        async def my_endpoint(settings: Settings = Depends(get_app_settings)):
            ...
    """
    return get_settings()


# ── Logger Dependency ────────────────────────────────────────────────────────

def get_logger(name: str = "aegis") -> logging.Logger:
    """
    Returns a named logger instance.

    Usage:
        @router.get("/")
        async def my_endpoint(log: logging.Logger = Depends(get_logger)):
            log.info("Request handled")
    """
    return logging.getLogger(name)


# ── Pagination Dependency ────────────────────────────────────────────────────

class PaginationParams:
    """
    Common query parameters for paginated list endpoints.

    Attributes:
        page:       Current page number (1-indexed).
        page_size:  Items per page.
        offset:     Computed offset for database/list slicing.
    """

    def __init__(
        self,
        page: int = Query(default=1, ge=1, description="Page number (1-indexed)"),
        page_size: int = Query(default=20, ge=1, le=200, description="Items per page (max 200)")
    ):
        self.page = page
        self.page_size = page_size
        self.offset = (page - 1) * page_size


# ── Authentication Placeholder ───────────────────────────────────────────────

async def get_current_user(
    authorization: Optional[str] = Header(default=None)
) -> dict:
    """
    Placeholder authentication dependency.

    In production this will:
    - Validate a Bearer JWT token
    - Decode user identity and roles
    - Enforce RBAC policies

    Currently returns a mock anonymous user dict for development.
    """
    # TODO: Replace with real JWT validation in production
    if authorization and authorization.startswith("Bearer "):
        # Placeholder: accept any non-empty token in development
        return {"user_id": "dev-user", "role": "researcher", "authenticated": True}
    # Anonymous / unauthenticated — allowed in development mode
    return {"user_id": "anonymous", "role": "guest", "authenticated": False}


# ── Database Session Placeholder ─────────────────────────────────────────────

async def get_db_session() -> AsyncGenerator:
    """
    Placeholder async database session dependency.

    In production this will:
    - Yield an SQLAlchemy AsyncSession
    - Commit on success, rollback on exception
    - Close the session in the finally block

    Currently yields None — no database connection is established.
    """
    # TODO: Replace with real AsyncSession from app.database.connection
    try:
        yield None
    finally:
        pass  # Close session here when database is integrated
