"""
Workflow Logger Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowLogger generating JSON logs, CSV logs, Markdown summaries, and structured log records.
"""

import csv
import datetime
import json
import os
import threading
from typing import Dict, Any, List, Optional


class WorkflowLogger:
    """
    Structured Execution Logger for Workflow Pipelines.
    """

    def __init__(self, workflow_id: str, log_dir: str = "logs/workflows"):
        self.workflow_id = workflow_id
        self.log_dir = log_dir
        self._lock = threading.RLock()
        self.entries: List[Dict[str, Any]] = []

        os.makedirs(self.log_dir, exist_ok=True)

    def log(self, level: str, message: str, stage: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Appends log entry to memory list."""
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "workflow_id": self.workflow_id,
            "level": level.upper(),
            "stage": stage or "SYSTEM",
            "message": message,
            "payload": payload or {},
        }
        with self._lock:
            self.entries.append(entry)
        return entry

    def info(self, message: str, stage: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Logs INFO entry."""
        return self.log("INFO", message, stage, payload)

    def warning(self, message: str, stage: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Logs WARNING entry."""
        return self.log("WARNING", message, stage, payload)

    def error(self, message: str, stage: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Logs ERROR entry."""
        return self.log("ERROR", message, stage, payload)

    def export_json(self, file_path: Optional[str] = None) -> str:
        """Exports log entries to JSON file."""
        target = file_path or os.path.join(self.log_dir, f"{self.workflow_id}_log.json")
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        with self._lock:
            with open(target, "w", encoding="utf-8") as f:
                json.dump(self.entries, f, indent=2)
        return target

    def export_csv(self, file_path: Optional[str] = None) -> str:
        """Exports log entries to CSV file."""
        target = file_path or os.path.join(self.log_dir, f"{self.workflow_id}_log.csv")
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        headers = ["timestamp", "workflow_id", "level", "stage", "message"]
        with self._lock:
            with open(target, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                for e in self.entries:
                    writer.writerow([e["timestamp"], e["workflow_id"], e["level"], e["stage"], e["message"]])
        return target

    def export_markdown(self, file_path: Optional[str] = None) -> str:
        """Exports log entries to Markdown execution report."""
        target = file_path or os.path.join(self.log_dir, f"{self.workflow_id}_summary.md")
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        lines = [
            f"# Workflow Execution Summary — `{self.workflow_id}`",
            f"**Generated:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "| Timestamp | Level | Stage | Message |",
            "| :--- | :--- | :--- | :--- |",
        ]
        with self._lock:
            for e in self.entries:
                lines.append(f"| {e['timestamp']} | **{e['level']}** | `{e['stage']}` | {e['message']} |")

        with open(target, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return target
