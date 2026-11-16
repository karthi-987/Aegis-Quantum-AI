"""File-system helper utilities for the backend foundation."""

from pathlib import Path
from typing import Iterable


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_directories(paths: Iterable[str | Path]) -> list[Path]:
    """Create each directory in the provided iterable."""
    return [ensure_directory(path) for path in paths]
