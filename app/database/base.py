"""Database base module for future ORM models."""

from typing import Any


class DatabaseBase:
    """Simple placeholder base class for future SQLAlchemy integration."""

    def to_dict(self) -> dict[str, Any]:
        """Return a serialisable representation of the model instance."""
        return {}
