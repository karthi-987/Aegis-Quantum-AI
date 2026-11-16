"""
TensorBoard Logger Module for Aegis Quantum AI (Task 5.2).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
TensorBoard Visualization & Metrics Telemetry:
Logs epoch scalar metrics (loss, accuracy, F1), model weight histograms, learning rates,
and artifact images (confusion matrix, ROC, PR curves, attention maps).
Degrades gracefully if TensorBoard package is unavailable.
"""

import os
from typing import Dict, Any, Union, Optional
import numpy as np
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

from app.experiment.experiment_utils import ensure_dir
from app.core.logging import logger


class TensorBoardLogger:
    """
    TensorBoard Event Logger.

    Logs training/validation scalars, histograms, learning rates, and artifact images.
    """

    def __init__(self, log_dir: str = "results/experiments/tensorboard") -> None:
        self.log_dir = ensure_dir(log_dir)
        self.writer: Optional[Any] = None

        if HAS_TENSORBOARD:
            try:
                self.writer = SummaryWriter(log_dir=self.log_dir)
                logger.info(f"[TensorBoardLogger] Initialized SummaryWriter at '{self.log_dir}'.")
            except Exception as e:
                logger.warning(f"[TensorBoardLogger] Failed to initialize SummaryWriter: {e}")

    def log_scalar(self, tag: str, scalar_value: float, step: int) -> None:
        """Logs scalar metric value at given step."""
        if self.writer is not None:
            self.writer.add_scalar(tag, float(scalar_value), global_step=step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int) -> None:
        """Logs dictionary of scalar metric values."""
        if self.writer is not None:
            for k, v in tag_scalar_dict.items():
                self.writer.add_scalar(f"{main_tag}/{k}", float(v), global_step=step)

    def log_histogram(self, tag: str, values: Union[torch.Tensor, np.ndarray], step: int) -> None:
        """Logs parameter or activation distribution histogram."""
        if self.writer is not None:
            vals = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values
            self.writer.add_histogram(tag, vals, global_step=step)

    def log_image(
        self,
        tag: str,
        img_tensor_or_path: Union[str, np.ndarray, torch.Tensor],
        step: int = 0,
    ) -> None:
        """Logs image array or file path to TensorBoard."""
        if self.writer is not None:
            try:
                if isinstance(img_tensor_or_path, str) and os.path.exists(img_tensor_or_path):
                    import matplotlib.image as mpimg
                    img_arr = mpimg.imread(img_tensor_or_path)
                    if img_arr.ndim == 3 and img_arr.shape[-1] in (3, 4):
                        img_arr = np.transpose(img_arr[:, :, :3], (2, 0, 1))
                    self.writer.add_image(tag, img_arr, global_step=step)
                elif isinstance(img_tensor_or_path, (np.ndarray, torch.Tensor)):
                    self.writer.add_image(tag, img_tensor_or_path, global_step=step)
            except Exception as e:
                logger.warning(f"[TensorBoardLogger] Failed to log image '{tag}': {e}")

    def close(self) -> None:
        """Flushes and closes TensorBoard SummaryWriter."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            logger.info("[TensorBoardLogger] Closed SummaryWriter.")
