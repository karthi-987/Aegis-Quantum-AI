"""
Enterprise logging configuration for Aegis Quantum AI.

Provides:
- Console (stdout) handler with colour-friendly format
- Rotating file handler for all application logs
- Rotating file handler for error-level logs only
- Auto-creation of log directory
"""
import sys
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import get_settings

settings = get_settings()


def setup_logging() -> logging.Logger:
    """
    Configures and returns the root 'aegis' application logger.

    Handlers:
        1. StreamHandler  → stdout (always active)
        2. RotatingFileHandler → logs/{LOG_FILE}  (all levels ≥ LOG_LEVEL)
        3. RotatingFileHandler → logs/{LOG_ERROR_FILE} (ERROR and above only)
    """
    log_format = (
        "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d — %(message)s"
    )
    date_format = "%Y-%m-%d %H:%M:%S"
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    formatter = logging.Formatter(fmt=log_format, datefmt=date_format)

    # ── Ensure log directory exists ──────────────────────────────────────────
    log_dir = Path(settings.LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    # ── Root aegis logger ────────────────────────────────────────────────────
    root_logger = logging.getLogger("aegis")
    root_logger.setLevel(log_level)

    # Prevent duplicate handlers if function is called multiple times
    if root_logger.handlers:
        return root_logger

    # ── Handler 1: Console ───────────────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # ── Handler 2: Rotating file (all levels) ───────────────────────────────
    app_log_path = log_dir / settings.LOG_FILE
    file_handler = RotatingFileHandler(
        filename=app_log_path,
        maxBytes=settings.LOG_MAX_BYTES,
        backupCount=settings.LOG_BACKUP_COUNT,
        encoding="utf-8"
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # ── Handler 3: Rotating file (errors only) ───────────────────────────────
    error_log_path = log_dir / settings.LOG_ERROR_FILE
    error_handler = RotatingFileHandler(
        filename=error_log_path,
        maxBytes=settings.LOG_MAX_BYTES,
        backupCount=settings.LOG_BACKUP_COUNT,
        encoding="utf-8"
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    root_logger.addHandler(error_handler)

    root_logger.info(
        f"Logging initialised | level={settings.LOG_LEVEL} | "
        f"file={app_log_path} | errors={error_log_path}"
    )
    return root_logger


# Module-level singleton logger instance
logger = setup_logging()
