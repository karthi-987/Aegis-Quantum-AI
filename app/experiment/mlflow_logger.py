"""
MLflow Logger Module for Aegis Quantum AI (Task 5.2).

Automatically logs parameters, metrics, and artifacts to MLflow if installed; disables gracefully otherwise.
"""

from typing import Dict, Any, Optional
from app.experiment.experiment_utils import safe_json_serialize
from app.core.logging import logger

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


class MLflowLogger:
    """
    MLflow Experiment Logger.

    Logs experiment runs, parameters, metrics, and artifacts to MLflow tracking server if available.
    """

    def __init__(self, experiment_name: str = "Aegis_Quantum_AI", tracking_uri: Optional[str] = None) -> None:
        self.enabled = HAS_MLFLOW
        self.active_run = None

        if self.enabled:
            try:
                if tracking_uri:
                    mlflow.set_tracking_uri(tracking_uri)
                mlflow.set_experiment(experiment_name)
                logger.info(f"[MLflowLogger] MLflow tracking initialized for experiment '{experiment_name}'.")
            except Exception as e:
                logger.warning(f"[MLflowLogger] Failed to initialize MLflow: {e}")
                self.enabled = False

    def start_run(self, run_name: Optional[str] = None) -> Optional[str]:
        """Starts MLflow run."""
        if self.enabled:
            try:
                self.active_run = mlflow.start_run(run_name=run_name)
                return self.active_run.info.run_id
            except Exception as e:
                logger.warning(f"[MLflowLogger] Failed to start run: {e}")
        return None

    def log_params(self, params: Dict[str, Any]) -> None:
        """Logs configuration parameters."""
        if self.enabled and self.active_run:
            try:
                clean_params = {k: str(v) for k, v in safe_json_serialize(params).items()}
                mlflow.log_params(clean_params)
            except Exception as e:
                logger.warning(f"[MLflowLogger] Failed to log params: {e}")

    def log_metrics(self, metrics: Dict[str, float], step: int = 0) -> None:
        """Logs metrics at step."""
        if self.enabled and self.active_run:
            try:
                clean_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.number))}
                mlflow.log_metrics(clean_metrics, step=step)
            except Exception as e:
                logger.warning(f"[MLflowLogger] Failed to log metrics: {e}")

    def log_artifact(self, local_path: str) -> None:
        """Logs local artifact file to MLflow."""
        if self.enabled and self.active_run:
            try:
                mlflow.log_artifact(local_path)
            except Exception as e:
                logger.warning(f"[MLflowLogger] Failed to log artifact '{local_path}': {e}")

    def end_run(self) -> None:
        """Ends active MLflow run."""
        if self.enabled and self.active_run:
            try:
                mlflow.end_run()
                self.active_run = None
            except Exception as e:
                logger.warning(f"[MLflowLogger] Failed to end run: {e}")
