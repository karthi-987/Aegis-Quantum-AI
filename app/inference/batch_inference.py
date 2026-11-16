"""
Batch Inference Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Memory-Efficient Batch Inference Engine:
Handles bulk threat detection over large-scale PCAP/SOC dataset dumps with mini-batching,
progress tracking callbacks, and automatic memory cleanup.
"""

from typing import Dict, Any, List, Optional, Callable, Union
import numpy as np
import torch
import torch.nn as nn

from app.inference.preprocessing import InputPreprocessor
from app.inference.postprocessing import OutputPostprocessor
from app.inference.inference_utils import LatencyTimer, batch_splitter
from app.core.logging import logger


class BatchInferenceEngine:
    """
    High-throughput batch inference engine for large datasets.

    Parameters
    ----------
    model : nn.Module
        Loaded Aegis model in eval mode.
    device : torch.device
        Compute device.
    input_dim : int, default=40
        Expected feature dimension.
    default_batch_size : int, default=64
        Default mini-batch processing size.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        input_dim: int = 40,
        default_batch_size: int = 64,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.input_dim = input_dim
        self.default_batch_size = default_batch_size

        self.preprocessor = InputPreprocessor(input_dim=input_dim)
        self.postprocessor = OutputPostprocessor()
        self.model_version = getattr(model.config, "version", "v1.0") if hasattr(model, "config") else "v1.0"

    def predict_batch(
        self,
        x_batch: Any,
        batch_size: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes mini-batched threat inference over a large dataset.

        Parameters
        ----------
        x_batch : Any
            Batch of feature inputs (2D NumPy array, DataFrame, list of vectors, or 2D Tensor).
        batch_size : Optional[int], default=None
            Mini-batch chunk size (defaults to ``self.default_batch_size``).
        progress_callback : Optional[Callable[[int, int], None]], default=None
            Optional callback function signature: ``fn(processed_count, total_count)``.

        Returns
        -------
        List[Dict[str, Any]]
            List of standardized production prediction payload dictionaries.
        """
        b_size = batch_size or self.default_batch_size
        full_arr = self.preprocessor.to_numpy(x_batch)

        if full_arr.ndim == 1:
            full_arr = full_arr.reshape(1, -1)

        total_samples = len(full_arr)
        all_results: List[Dict[str, Any]] = []

        logger.info(f"[BatchInferenceEngine] Processing batch of {total_samples} samples (batch_size={b_size})...")

        with LatencyTimer() as timer:
            processed_so_far = 0
            for chunk in batch_splitter(full_arr, batch_size=b_size):
                chunk_tensor = self.preprocessor.preprocess(chunk, device=self.device)

                with torch.no_grad():
                    logits = self.model(chunk_tensor)

                chunk_results = self.postprocessor.postprocess_batch(
                    batch_logits_or_probs=logits,
                    is_logits=True,
                    latency_ms=0.0,  # Will update total timing
                    device_str=str(self.device),
                    model_version=self.model_version,
                )
                all_results.extend(chunk_results)

                processed_so_far += len(chunk)
                if progress_callback is not None:
                    progress_callback(processed_so_far, total_samples)

        # Update per-sample timing based on total wall-clock time
        total_time_ms = timer.elapsed_ms
        per_sample_ms = round(total_time_ms / max(total_samples, 1), 4)

        for res in all_results:
            res["latency_ms"] = per_sample_ms

        logger.info(f"[BatchInferenceEngine] Completed batch inference in {total_time_ms:.2f} ms ({per_sample_ms:.4f} ms/sample).")
        return all_results
