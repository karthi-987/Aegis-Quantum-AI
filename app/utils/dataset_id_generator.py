"""
Dataset ID generator for Aegis Quantum AI.

Produces sequential, human-readable Dataset IDs in the format::

    DS_YYYYMMDD_XXX

where ``YYYYMMDD`` is today's UTC date and ``XXX`` is a zero-padded,
monotonically increasing sequence number scoped to that date.

Examples
--------
    DS_20260804_001   ← first upload on 2026-08-04
    DS_20260804_002   ← second upload on the same day
    DS_20260805_001   ← first upload on the next day

Design
------
- Sequence numbers are derived by scanning the ``datasets/metadata/`` directory
  for existing ``DS_<date>_*`` files, so the generator is stateless and
  survives process restarts without a database or in-memory counter.
- Thread / coroutine safe: a ``threading.Lock`` prevents two concurrent
  uploads from receiving the same sequence number within a single process.
- Zero external dependencies beyond the standard library and existing
  project infrastructure.
"""
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import logger

# Module-level lock — ensures sequential numbering under concurrent uploads
# within a single Python process.
_id_lock: threading.Lock = threading.Lock()


def _today_utc() -> str:
    """Return today's date in ``YYYYMMDD`` format (UTC)."""
    return datetime.now(tz=timezone.utc).strftime("%Y%m%d")


def _next_sequence(metadata_dir: Path, date_str: str) -> int:
    """
    Scan *metadata_dir* for existing Dataset IDs on *date_str* and return
    the next available sequence number.

    Parameters
    ----------
    metadata_dir:
        The ``datasets/metadata/`` directory produced by :class:`StorageManager`.
    date_str:
        Date component of the ID in ``YYYYMMDD`` format.

    Returns
    -------
    int
        The next sequential number (starting at 1).
    """
    prefix = f"DS_{date_str}_"
    max_seq: int = 0

    if metadata_dir.exists():
        for meta_file in metadata_dir.glob(f"{prefix}*.json"):
            stem = meta_file.stem  # e.g. "DS_20260804_003"
            try:
                seq_part = stem.split("_")[-1]  # "003"
                seq_num = int(seq_part)
                if seq_num > max_seq:
                    max_seq = seq_num
            except (ValueError, IndexError):
                # Malformed filename — skip silently
                logger.warning(
                    "Skipping malformed metadata filename during ID scan: %s",
                    meta_file.name,
                )

    return max_seq + 1


def generate_dataset_id() -> str:
    """
    Generate the next available Dataset ID in ``DS_YYYYMMDD_XXX`` format.

    Thread-safe: acquires a module-level lock for the duration of the scan
    so that two concurrent uploads cannot receive the same ID.

    Returns
    -------
    str
        A unique Dataset ID, e.g. ``DS_20260804_001``.

    Raises
    ------
    RuntimeError
        If the sequence number exceeds 999 on a single day (extremely
        unlikely in practice; treat as a hard guard).
    """
    settings = get_settings()
    metadata_dir = Path(settings.DATASET_METADATA_DIR).resolve()

    with _id_lock:
        date_str = _today_utc()
        seq = _next_sequence(metadata_dir, date_str)

        if seq > 999:
            raise RuntimeError(
                f"Dataset ID sequence exhausted for date {date_str}: "
                f"maximum of 999 uploads per day is supported."
            )

        dataset_id = f"DS_{date_str}_{seq:03d}"
        logger.debug("Generated Dataset ID: %s", dataset_id)
        return dataset_id
