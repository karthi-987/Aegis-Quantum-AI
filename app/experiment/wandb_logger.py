"""
Weights & Biases Logger Module for Aegis Quantum AI (Task 5.2).

Automatically logs runs, metrics, images, and checkpoints to Weights & Biases (wandb) if installed;
disables gracefully otherwise.
"""

from typing import Dict, Any, Optional
from app.experiment.experiment_utils import safe_json_serialize
from app.core.logging import logger

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


class WandbLogger:
    """
    Weights & Biases (wandb) Experiment Logger.

    Logs metrics, config, images, and model artifacts to wandb if available.
    """

    def __init__(
        self,
        project: str = "Aegis_Quantum_AI",
        entity: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.enabled = HAS_WANDB
        self.run = None

        if self.enabled:
            try:
                self.run = wandb.init(project=project, entity=entity, config=config, reinit=True)
                logger.info(f"[WandbLogger] Weights & Biases initialized for project '{project}'.")
            except Exception as e:
                logger.warning(f"[WandbLogger] Failed to initialize wandb: {e}")
                self.enabled = False

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Logs metrics dictionary."""
        if self.enabled and self.run:
            try:
                clean_dict = safe_json_serialize(metrics)
                wandb.log(clean_dict, step=step)
            except Exception as e:
                logger.warning(f"[WandbLogger] Failed to log metrics: {e}")

    def log_artifact(self, file_path: str, name: str, artifact_type: str = "model") -> None:
        """Logs model checkpoint or report artifact to wandb."""
        if self.enabled and self.run:
            try:
                art = wandb.Artifact(name=name, type=artifact_type)
                art.add_file(file_path)
                wandb.log_artifact(art)
            except Exception as e:
                logger.warning(f"[WandbLogger] Failed to log artifact: {e}")

    def finish(self) -> None:
        """Finishes active wandb run."""
        if self.enabled and self.run:
            try:
                wandb.finish()
                self.run = None
            except Exception as e:
                logger.warning(f"[WandbLogger] Failed to finish wandb run: {e}")
