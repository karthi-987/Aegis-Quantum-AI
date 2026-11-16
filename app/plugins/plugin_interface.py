"""
Plugin Interface Module for Aegis Quantum AI (Task 7.7).

Defines abstract base classes and interfaces for all plugin types.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, Any, List, Optional, Union


class PluginCategory(str, Enum):
    """Supported plugin category enumerations."""
    DATASET = "dataset"
    MODEL = "model"
    VISUALIZATION = "visualization"
    REPORT = "report"
    TRAINING = "training"
    EVALUATION = "evaluation"
    DASHBOARD_WIDGET = "dashboard_widget"
    BENCHMARK = "benchmark"
    OTHER = "other"


class BasePlugin(ABC):
    """
    Abstract Base Class for all Aegis Quantum AI Plugins.
    """

    @abstractmethod
    def initialize(self, context: Optional[Dict[str, Any]] = None) -> bool:
        """Initializes plugin resources and state."""
        pass

    @abstractmethod
    def execute(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Executes plugin main functionality."""
        pass

    @abstractmethod
    def shutdown(self) -> bool:
        """Cleanly terminates plugin resources."""
        pass

    @abstractmethod
    def metadata(self) -> Dict[str, Any]:
        """Returns plugin metadata information dictionary."""
        pass


class DatasetPlugin(BasePlugin):
    """Base class for custom dataset loader plugins."""

    @abstractmethod
    def load_dataset(self, path_or_config: Any) -> Dict[str, Any]:
        """Loads and returns dataset tensors or arrays."""
        pass


class ModelPlugin(BasePlugin):
    """Base class for custom neural network architecture plugins."""

    @abstractmethod
    def build_model(self, model_config: Dict[str, Any]) -> Any:
        """Instantiates custom PyTorch or Hybrid Quantum model."""
        pass


class VisualizationPlugin(BasePlugin):
    """Base class for custom visualization and plotting plugins."""

    @abstractmethod
    def render_chart(self, data: Dict[str, Any]) -> Any:
        """Renders custom Matplotlib or PyQt figure."""
        pass


class ReportPlugin(BasePlugin):
    """Base class for custom report export plugins."""

    @abstractmethod
    def generate_report(self, results: Dict[str, Any], output_dir: str) -> str:
        """Generates custom formatted report file and returns path."""
        pass


class TrainingPlugin(BasePlugin):
    """Base class for custom training callback / algorithm plugins."""

    @abstractmethod
    def on_train_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Executed at each epoch end during model training."""
        pass


class EvaluationPlugin(BasePlugin):
    """Base class for custom evaluation metric plugins."""

    @abstractmethod
    def evaluate(self, y_true: Any, y_pred: Any) -> Dict[str, float]:
        """Computes custom evaluation metric dict."""
        pass


class DashboardWidgetPlugin(BasePlugin):
    """Base class for custom PySide6 MLOps Dashboard UI widget plugins."""

    @abstractmethod
    def create_widget(self, parent: Optional[Any] = None) -> Any:
        """Creates and returns PySide6 QWidget instance."""
        pass


class BenchmarkPlugin(BasePlugin):
    """Base class for custom hardware or quantum benchmark plugins."""

    @abstractmethod
    def run_benchmark(self, model: Any, test_input: Any) -> Dict[str, Any]:
        """Runs custom benchmarking suite."""
        pass
