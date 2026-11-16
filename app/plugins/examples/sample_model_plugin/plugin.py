"""
Sample Model Plugin Entry Point.
"""

from typing import Dict, Any, Optional
import torch.nn as nn
from app.plugins.plugin_interface import ModelPlugin


class SampleModelPluginImplementation(ModelPlugin):
    def initialize(self, context: Optional[Dict[str, Any]] = None) -> bool:
        return True

    def execute(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {"model": self.build_model(inputs or {})}

    def shutdown(self) -> bool:
        return True

    def metadata(self) -> Dict[str, Any]:
        return {
            "plugin_id": "sample_model_plugin",
            "name": "Sample Model Plugin",
            "version": "1.0.0",
        }

    def build_model(self, model_config: Dict[str, Any]) -> Any:
        return nn.Linear(30, 2)
