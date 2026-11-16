"""
Sample Dataset Plugin Entry Point.
"""

from typing import Dict, Any, Optional
import torch
from app.plugins.plugin_interface import DatasetPlugin


class SampleDatasetPluginImplementation(DatasetPlugin):
    def initialize(self, context: Optional[Dict[str, Any]] = None) -> bool:
        return True

    def execute(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.load_dataset(inputs)

    def shutdown(self) -> bool:
        return True

    def metadata(self) -> Dict[str, Any]:
        return {
            "plugin_id": "sample_dataset_plugin",
            "name": "Sample Dataset Plugin",
            "version": "1.0.0",
        }

    def load_dataset(self, path_or_config: Any) -> Dict[str, Any]:
        X = torch.randn(50, 30)
        y = torch.randint(0, 2, (50,))
        return {"X": X, "y": y, "num_samples": 50}
