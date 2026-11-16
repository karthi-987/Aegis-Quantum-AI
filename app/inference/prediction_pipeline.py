"""
Prediction Pipeline Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
End-to-End Prediction Lifecycle Pipeline:
Orchestrates raw feature data preprocessing, PyTorch forward execution under torch.no_grad(),
Softmax activation, multi-metric confidence estimation, threat class mapping, and payload formatting.
"""

from typing import Dict, Any, List, Optional, Union
import numpy as np
import torch
import torch.nn as nn

from app.inference.preprocessing import InputPreprocessor
from app.inference.postprocessing import OutputPostprocessor
from app.inference.inference_utils import LatencyTimer
from app.core.logging import logger


class PredictionPipeline:
    """
    End-to-end prediction pipeline orchestrating preprocess -> model forward -> postprocess.

    Parameters
    ----------
    model : nn.Module
        Instantiated Aegis model.
    device : torch.device
        Target compute device.
    input_dim : int, default=40
        Expected input feature vector dimension.
    class_labels : Optional[List[str]], default=None
        Custom human-readable class category names.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        input_dim: int = 40,
        class_labels: Optional[List[str]] = None,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.input_dim = input_dim

        self.preprocessor = InputPreprocessor(input_dim=input_dim)
        self.postprocessor = OutputPostprocessor(class_labels=class_labels)
        self.model_version = getattr(model.config, "version", "v1.0") if hasattr(model, "config") else "v1.0"

    def execute_pipeline(
        self,
        x: Any,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Executes end-to-end prediction pipeline for a single sample or 2D batch.

        Parameters
        ----------
        x : Any
            Input features (1D vector or 2D batch).

        Returns
        -------
        Union[Dict[str, Any], List[Dict[str, Any]]]
            Single dictionary or list of dictionaries matching production payload schema.
        """
        with LatencyTimer() as timer:
            tensor_x = self.preprocessor.preprocess(x, device=self.device)

            with torch.no_grad():
                logits = self.model(tensor_x)

        is_single = tensor_x.shape[0] == 1

        if is_single:
            return self.postprocessor.postprocess_single(
                logits_or_probs=logits,
                is_logits=True,
                latency_ms=timer.elapsed_ms,
                device_str=str(self.device),
                model_version=self.model_version,
            )
        else:
            return self.postprocessor.postprocess_batch(
                batch_logits_or_probs=logits,
                is_logits=True,
                latency_ms=timer.elapsed_ms,
                device_str=str(self.device),
                model_version=self.model_version,
            )
