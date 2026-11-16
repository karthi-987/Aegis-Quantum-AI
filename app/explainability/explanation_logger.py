"""
Explanation Logger Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationLogger for auditing XAI requests, execution latency, cache hits/misses,
warnings, errors, model/dataset metadata, and exporting JSON/CSV activity logs.
"""

import datetime
import json
import os
import uuid
from typing import Dict, Any, List, Optional
from app.core.logging import logger


class ExplanationLogger:
    """
    Structured Logging & Audit Manager for XAI Operations.
    """

    def __init__(self, log_dir: Optional[str] = "logs/xai"):
        self.log_dir = os.path.abspath(log_dir) if log_dir else None
        self.history: List[Dict[str, Any]] = []

        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)

    def log_request(
        self,
        method: str,
        model_info: str,
        dataset_info: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> str:
        """Logs an incoming explanation request and returns request UUID."""
        req_id = request_id or str(uuid.uuid4())[:8]
        entry = {
            "request_id": req_id,
            "event": "request_initiated",
            "method": method,
            "model_info": model_info,
            "dataset_info": dataset_info or "unknown",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        self.history.append(entry)
        logger.info(f"[XAI Audit #{req_id}] Request initiated: method={method}, model={model_info}")
        return req_id

    def log_execution(self, request_id: str, exec_time: float, success: bool = True) -> None:
        """Logs execution completion and timing."""
        entry = {
            "request_id": request_id,
            "event": "execution_completed",
            "execution_time_seconds": exec_time,
            "success": success,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        self.history.append(entry)

    def log_cache_hit(self, request_id: str, cache_key: str) -> None:
        """Logs cache hit event."""
        self.history.append({
            "request_id": request_id,
            "event": "cache_hit",
            "cache_key": cache_key,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })

    def log_cache_miss(self, request_id: str, cache_key: str) -> None:
        """Logs cache miss event."""
        self.history.append({
            "request_id": request_id,
            "event": "cache_miss",
            "cache_key": cache_key,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })

    def log_warnings(self, request_id: str, warnings: List[str]) -> None:
        """Logs warnings associated with a request."""
        if warnings:
            self.history.append({
                "request_id": request_id,
                "event": "warnings_encountered",
                "warnings": warnings,
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            })

    def log_errors(self, request_id: str, errors: List[str]) -> None:
        """Logs error list associated with a request."""
        if errors:
            self.history.append({
                "request_id": request_id,
                "event": "errors_encountered",
                "errors": errors,
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            })

    def log_statistics(self, request_id: str, stats_dict: Dict[str, Any]) -> None:
        """Logs statistical breakdown of explanation result."""
        self.history.append({
            "request_id": request_id,
            "event": "statistics_logged",
            "statistics": stats_dict,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })

    def get_history(self) -> List[Dict[str, Any]]:
        """Returns complete list of logged activity events."""
        return list(self.history)

    def export_logs(self, file_path: Optional[str] = None, format: str = "json") -> str:
        """Exports audit logs to JSON file."""
        target_path = file_path or (
            os.path.join(self.log_dir, "xai_audit_log.json") if self.log_dir else "logs/xai_audit_log.json"
        )
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

        return target_path
