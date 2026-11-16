"""
Stage Runner Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Isolated Stage Execution with Telemetry:
Each ``StageRunner.run()`` call:

  1. Records wall-clock start / end timestamps.
  2. Captures any exception thrown by the stage callable.
  3. Returns a structured ``StageResult`` containing status, elapsed time,
     output data, and error information.
  4. Applies optional retry logic with configurable attempts and back-off.

This design ensures that a single failed stage cannot corrupt the overall
pipeline context and allows the ``PipelineManager`` to decide whether to
abort, skip, or retry based on the ``StageResult.status``.
"""

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from app.core.logging import logger


# ---------------------------------------------------------------------------
# StageResult
# ---------------------------------------------------------------------------

@dataclass
class StageResult:
    """
    Result container for a single pipeline stage execution.

    Attributes
    ----------
    stage_name : str
    status : str
        One of ``'SUCCESS'``, ``'FAILED'``, ``'SKIPPED'``, ``'RETRY_EXHAUSTED'``.
    output : Dict[str, Any]
        Stage output data (merged into pipeline context on success).
    elapsed_sec : float
        Wall-clock time in seconds.
    error : Optional[str]
        Exception message if status is ``'FAILED'``.
    traceback_str : Optional[str]
        Full traceback string if available.
    attempts : int
        Number of execution attempts.
    """

    stage_name: str
    status: str = "SUCCESS"
    output: Dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    error: Optional[str] = None
    traceback_str: Optional[str] = None
    attempts: int = 1

    @property
    def succeeded(self) -> bool:
        return self.status == "SUCCESS"

    @property
    def failed(self) -> bool:
        return self.status in ("FAILED", "RETRY_EXHAUSTED")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "status": self.status,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "error": self.error,
            "attempts": self.attempts,
        }


# ---------------------------------------------------------------------------
# StageRunner
# ---------------------------------------------------------------------------

class StageRunner:
    """
    Individual Pipeline Stage Execution Engine.

    Wraps a stage callable with timing, error capture, and retry logic.

    Parameters
    ----------
    max_retries : int, default=0
        Number of retry attempts on failure (0 = no retry).
    retry_delay_sec : float, default=1.0
        Seconds to wait between retry attempts.
    raise_on_failure : bool, default=False
        If ``True``, re-raises exceptions instead of capturing them.

    Examples
    --------
    >>> runner = StageRunner(max_retries=1)
    >>> result = runner.run("my_stage", my_fn, context)
    >>> result.succeeded
    True
    """

    def __init__(
        self,
        max_retries: int = 0,
        retry_delay_sec: float = 1.0,
        raise_on_failure: bool = False,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        self.max_retries = max_retries
        self.retry_delay_sec = retry_delay_sec
        self.raise_on_failure = raise_on_failure

    def run(
        self,
        stage_name: str,
        fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        context: Dict[str, Any],
    ) -> StageResult:
        """
        Execute stage callable with timing, error capture, and retry.

        Parameters
        ----------
        stage_name : str
            Stage identifier for logging.
        fn : Callable
            Stage function accepting ``context`` dict and returning output dict.
        context : Dict[str, Any]
            Shared pipeline context.

        Returns
        -------
        StageResult
        """
        total_attempts = self.max_retries + 1
        last_error: Optional[str] = None
        last_tb: Optional[str] = None

        for attempt in range(1, total_attempts + 1):
            logger.info(
                f"[StageRunner] ▶ Running stage '{stage_name}'"
                + (f" (attempt {attempt}/{total_attempts})" if total_attempts > 1 else "")
            )
            t_start = time.perf_counter()
            try:
                output = fn(context) or {}
                elapsed = time.perf_counter() - t_start
                logger.info(
                    f"[StageRunner] ✔ Stage '{stage_name}' completed in {elapsed:.2f}s."
                )
                return StageResult(
                    stage_name=stage_name,
                    status="SUCCESS",
                    output=output,
                    elapsed_sec=elapsed,
                    attempts=attempt,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t_start
                last_error = str(exc)
                last_tb = traceback.format_exc()
                logger.warning(
                    f"[StageRunner] ✖ Stage '{stage_name}' FAILED "
                    f"(attempt {attempt}/{total_attempts}): {exc}"
                )
                if attempt < total_attempts:
                    logger.info(
                        f"[StageRunner] Retrying '{stage_name}' "
                        f"in {self.retry_delay_sec}s…"
                    )
                    time.sleep(self.retry_delay_sec)
                else:
                    if self.raise_on_failure:
                        raise

        final_status = "RETRY_EXHAUSTED" if total_attempts > 1 else "FAILED"
        return StageResult(
            stage_name=stage_name,
            status=final_status,
            output={},
            elapsed_sec=elapsed,
            error=last_error,
            traceback_str=last_tb,
            attempts=total_attempts,
        )

    def skip(self, stage_name: str, reason: str = "") -> StageResult:
        """
        Return a ``SKIPPED`` ``StageResult`` without executing any callable.

        Parameters
        ----------
        stage_name : str
        reason : str, default=''

        Returns
        -------
        StageResult
        """
        logger.info(
            f"[StageRunner] ⊘ Skipping stage '{stage_name}'. "
            + (f"Reason: {reason}" if reason else "")
        )
        return StageResult(
            stage_name=stage_name,
            status="SKIPPED",
            output={},
            elapsed_sec=0.0,
            error=reason,
            attempts=0,
        )
