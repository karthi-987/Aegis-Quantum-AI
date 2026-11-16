"""Path utilities for resolving application directories."""

from pathlib import Path


def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    """Resolve a relative path from the project root."""
    return project_root() / Path(path) if not Path(path).is_absolute() else Path(path)
