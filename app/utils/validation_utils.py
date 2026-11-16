"""Shared validation helpers for API inputs and service parameters."""

from typing import Any


def is_non_empty_string(value: Any) -> bool:
    """Return True when a value is a non-empty string."""
    return isinstance(value, str) and bool(value.strip())
