"""
Realtime Inference Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Low-Latency Realtime Threat Prediction Engine:
Optimized for single-sample line-rate network packet threat detection with
persistent model memory, minimal allocations, and an LRU prediction cache.
"""

from typing import Dict, Any, Optional, Union, Tuple
import collections
import hashlib
import numpy as np
import torch
import torch.nn as nn

from app.inference.preprocessing import InputPreprocessor
from app.inference.postprocessing import OutputPostprocessor
from app.inference.inference_utils import LatencyTimer
from app.core.logging import logger


class RealtimeInferenceEngine:
    """
    Real-time persistent inference engine for low-latency threat detection.

    Parameters
    ----------
    model : nn.Module
        Loaded Aegis model in eval mode.
    device : torch.device
        Compute device.
    input_dim : int, default=40
        Expected input feature size.
    cache_size : int, default=1000
        Maximum size for the LRU prediction cache (0 disables cache).
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        input_dim: int = 40,
        cache_size: int = 1000,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.input_dim = input_dim
        self.cache_size = cache_size

        self.preprocessor = InputPreprocessor(input_dim=input_dim)
        self.postprocessor = OutputPostprocessor()

        self._cache: Dict[str, Dict[str, Any]] = collections.OrderedDict()
        self.model_version = getattr(model.config, "version", "v1.0") if hasattr(model, "config") else "v1.0"

    def _hash_input(self, x_arr: np.ndarray) -> str:
        """Generates MD5 hash for feature array for cache lookup."""
        return hashlib.md5(x_arr.tobytes()).hexdigest()

    def predict_realtime(
        self,
        x: Any,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes real-time single-sample threat prediction.

        Parameters
        ----------
        x : Any
            Single feature vector (list, 1D array, DataFrame row, or Tensor).
        use_cache : bool, default=True
            Whether to consult LRU cache.

        Returns
        -------
        Dict[str, Any]
            Standardized production prediction payload.
        """
        with LatencyTimer() as timer:
            x_arr = self.preprocessor.to_numpy(x).ravel()

            # Cache lookup
            if use_cache and self.cache_size > 0:
                cache_key = self._hash_input(x_arr)
                if cache_key in self._cache:
                    cached_res = self._cache[cache_key].copy()
                    # Move to end (LRU)
                    self._cache.move_to_end(cache_key)
                    cached_res["latency_ms"] = round(timer.elapsed_ms, 3)
                    cached_res["from_cache"] = True
                    return cached_res

            # Preprocess tensor
            tensor_x = self.preprocessor.preprocess(x_arr, device=self.device)

            # Model Forward Pass
            with torch.no_grad():
                logits = self.model(tensor_x)

        # Postprocess
        result = self.postprocessor.postprocess_single(
            logits_or_probs=logits,
            is_logits=True,
            latency_ms=timer.elapsed_ms,
            device_str=str(self.device),
            model_version=self.model_version,
        )
        result["from_cache"] = False

        # Cache insert
        if use_cache and self.cache_size > 0:
            cache_key = self._hash_input(x_arr)
            self._cache[cache_key] = result.copy()
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)  # Evict oldest

        return result

    def clear_cache(self) -> None:
        """Clears the LRU prediction cache."""
        self._cache.clear()
        logger.debug("[RealtimeInferenceEngine] Prediction cache cleared.")
