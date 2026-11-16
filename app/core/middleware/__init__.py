"""
Middleware package for Aegis Quantum AI.

Contains:
- RequestLoggingMiddleware: logs method, path, status, and duration for every request.
"""
from app.core.middleware.request_logger import RequestLoggingMiddleware

__all__ = ["RequestLoggingMiddleware"]
