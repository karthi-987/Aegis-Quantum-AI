"""
Database connection module for Aegis Quantum AI.

PLACEHOLDER — not connected to a live database.

When a database is needed, replace the stubs below with:
    - SQLAlchemy async engine using `create_async_engine`
    - AsyncSession factory using `async_sessionmaker`
    - Context-managed session in `get_async_session`

Recommended libraries (add to requirements.txt when ready):
    sqlalchemy[asyncio]>=2.0
    asyncpg                  # PostgreSQL async driver
    alembic                  # Schema migration tool
"""
from typing import AsyncGenerator
from app.core.config import get_settings
from app.core.logging import logger

settings = get_settings()


class DatabaseConnection:
    """
    Placeholder database connection manager.

    Responsibilities (when implemented):
    - Create and manage the async SQLAlchemy engine
    - Provide session factories for dependency injection
    - Handle connection pool lifecycle
    """

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._engine = None
        self._session_factory = None
        logger.info(
            f"DatabaseConnection initialised (placeholder) — URL: {self.database_url}"
        )

    async def connect(self) -> None:
        """
        Establish database connection.
        Replace this stub with actual engine creation:

            self._engine = create_async_engine(
                self.database_url,
                pool_size=settings.DATABASE_POOL_SIZE,
                max_overflow=settings.DATABASE_MAX_OVERFLOW,
                echo=settings.DATABASE_ECHO,
            )
        """
        logger.info("Database connect() called — placeholder, no connection made.")

    async def disconnect(self) -> None:
        """
        Gracefully close database connection pool.
        Replace with: await self._engine.dispose()
        """
        logger.info("Database disconnect() called — placeholder, nothing to close.")

    async def get_session(self) -> AsyncGenerator:
        """
        Yields an async database session for dependency injection.
        Replace with a real AsyncSession context manager.
        """
        logger.debug("get_session() called — yielding None (placeholder).")
        yield None


# Singleton instance — imported by dependencies.py
db_connection = DatabaseConnection(database_url=settings.DATABASE_URL)
