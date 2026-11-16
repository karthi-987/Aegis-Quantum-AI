"""
Plugin Sandbox Module for Aegis Quantum AI (Task 7.7).

Defines PluginSandbox executing plugin code safely with exception isolation.
"""

import time
from dataclasses import dataclass
from typing import Dict, Any, Optional, Callable
from app.core.logging import logger


@dataclass
class SandboxResult:
    """Dataclass holding plugin execution outcomes."""
    success: bool
    output: Any = None
    error: Optional[Exception] = None
    duration_sec: float = 0.0


class PluginSandbox:
    """
    Isolated Execution Wrapper for Plugins.
    """

    @staticmethod
    def execute_safely(func: Callable, *args, **kwargs) -> SandboxResult:
        """
        Executes callable inside exception isolation wrapper.

        Parameters
        ----------
        func : Callable
        args, kwargs : arguments passed to func

        Returns
        -------
        SandboxResult
        """
        start_time = time.time()
        try:
            res = func(*args, **kwargs)
            duration = time.time() - start_time
            return SandboxResult(success=True, output=res, duration_sec=duration)
        except Exception as exc:
            duration = time.time() - start_time
            logger.error(f"[PluginSandbox] Caught exception during plugin execution: {exc}")
            return SandboxResult(success=False, error=exc, duration_sec=duration)
