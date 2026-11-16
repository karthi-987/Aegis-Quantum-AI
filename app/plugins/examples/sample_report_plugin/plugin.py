"""
Sample Report Plugin Entry Point.
"""

from typing import Dict, Any, Optional
from app.plugins.plugin_interface import ReportPlugin


class SampleReportPluginImplementation(ReportPlugin):
    def initialize(self, context: Optional[Dict[str, Any]] = None) -> bool:
        return True

    def execute(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {"report_path": self.generate_report(inputs or {}, ".")}

    def shutdown(self) -> bool:
        return True

    def metadata(self) -> Dict[str, Any]:
        return {
            "plugin_id": "sample_report_plugin",
            "name": "Sample Report Plugin",
            "version": "1.0.0",
        }

    def generate_report(self, results: Dict[str, Any], output_dir: str) -> str:
        return f"{output_dir}/sample_report.txt"
