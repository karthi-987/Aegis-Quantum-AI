"""
RequestLoggingMiddleware — Starlette/FastAPI middleware that logs each HTTP
request with its method, path, response status code, and processing duration.
"""
import time
import logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("aegis.middleware")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs every incoming HTTP request and outgoing response.

    Log format:
        → METHOD path
        ← status_code METHOD path  [duration ms]
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        """Process request, log metadata, and forward to the next handler."""
        start_time = time.perf_counter()

        # Skip noisy health-check noise in logs if desired
        if request.url.path not in ("/api/v1/health", "/health"):
            logger.info(f"→ {request.method} {request.url.path}")

        response: Response = await call_next(request)

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        log_fn = logger.info if response.status_code < 400 else logger.warning
        log_fn(
            f"← {response.status_code} {request.method} {request.url.path} "
            f"[{duration_ms} ms]"
        )

        # Attach processing time to response headers for debugging
        response.headers["X-Process-Time-Ms"] = str(duration_ms)
        return response
