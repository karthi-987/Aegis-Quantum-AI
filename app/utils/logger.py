"""Thin logging helpers for the Aegis platform."""

import logging
from typing import Optional


def get_logger(name: str = "aegis", level: Optional[int] = None) -> logging.Logger:
    """Return a configured logger instance for application modules."""
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    return logger
